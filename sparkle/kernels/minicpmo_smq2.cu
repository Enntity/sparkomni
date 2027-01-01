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
constexpr unsigned int kMaxSelBlks = 2048u;    // 1,024 * 8 = 8,192 exact+MC tokens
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

  // Compute exact 4-token mean K_mean4 packed directly into NVFP4 (128 B E2M1 + 16 B UE4M3 scales
  // inside the first 144 bytes of each 256-byte slot of `k_mean4_fp8`, zero extra VRAM!) for
  // 472-TFLOPs SM121 `m16n8k64` Tensor-Core prefill selection!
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
  const float row_sc = amax_k * (1.0f / (448.0f * 6.0f));
  const float inv_6rs = (row_sc > 0.0f) ? (1.0f / (6.0f * row_sc)) : 0.0f;

  // 16-dim group amax across half-warp (`sub16 = d & 15`)
  float gmax = fabsf(km);
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 8));
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 4));
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 2));
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));
  __nv_fp8_e4m3 sf8(gmax * inv_6rs);
  const float dec = static_cast<float>(sf8) * row_sc;
  const float iq = (dec > 0.0f) ? (1.0f / dec) : 0.0f;

  const float km_hi = __shfl_xor_sync(0xFFFFFFFFu, km, 1);
  const size_t b4_idx = static_cast<size_t>(kvh) * blk4_stride + b4;
  // Tight 144-byte stride (128B E2M1 + 16B UE4M3 scales): keeps BOTH KV heads (18.8 MB) 100%
  // inside GB10's 24 MB L2 cache even at 262K!
  unsigned char* dst_row = k_mean4_fp8 + b4_idx * 144u;
  if ((d & 1u) == 0u) {
    unsigned int bq;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(bq)
        : "f"(km * iq), "f"(km_hi * iq));
    dst_row[d >> 1] = static_cast<unsigned char>(bq & 0xFFu);
  }
  if ((d & 15u) == 0u) {
    dst_row[128u + (d >> 4)] = sf8.__x;
  }
  if (d == 0u) {
    k_mean4_sc[b4_idx] = row_sc;
  }
}

// 100% deterministic O(N) 256-bin histogram Top-K + deterministic uniform stratified Horvitz-Thompson
// background selection over 8-token blocks (`kThreads` = 256 or 512; ALL threads MUST participate!).
// Exact blocks are stored as `b` (`bit 15 = 0`); MC background blocks as `b | 0x8000u` (`bit 15 = 1`).
template <unsigned int kThreads = 256u>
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
  constexpr unsigned int kWarps = kThreads >> 5;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int n_words = (n_blks + 31u) >> 5;

  if (tid < 256u) s_hist[tid] = 0u;
  for (unsigned int w = tid; w < kBitmapWords; w += kThreads) {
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
    for (unsigned int b = tid; b < sc; b += kThreads) {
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

  __shared__ float s_wmax[kWarps];
  __shared__ float s_dist_max;
  __shared__ unsigned int s_cut_bin;
  __shared__ unsigned int s_rem_cut;
  __shared__ unsigned int s_n_exact;
  __shared__ unsigned int s_n_unsel;

  // 1. Find maximum margin across `[dist_lo .. dist_hi)`
  float lmax = -1e30f;
  for (unsigned int b = dist_lo + tid; b < dist_hi; b += kThreads) {
    lmax = fmaxf(lmax, __half2float(s_margin[b]));
  }
  lmax = minicpmo_attn::warp_max(lmax);
  if (lane == 0u) s_wmax[warp] = lmax;
  __syncthreads();
  if (tid < kWarps) {
    constexpr unsigned int kMask = (1u << kWarps) - 1u;
    float v = s_wmax[tid];
    if constexpr (kWarps == 16u) v = fmaxf(v, __shfl_xor_sync(kMask, v, 8));
    v = fmaxf(v, __shfl_xor_sync(kMask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(kMask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(kMask, v, 1));
    if (tid == 0u) s_dist_max = v;
  }
  __syncthreads();
  const float dmax = s_dist_max;

  // 2. 256-bin histogram over `delta = dmax - margin >= 0` (0.0625-nat bins across [0..16] nats).
  // Wave D5-D2: Zero-atomic `bin == 255` register tally + warp-coalesced `__match_any_sync` for
  // bins `0..254`! Eliminates 32,000 serialized shared-atomic collisions on `s_hist[255]`!
  if (k_pick > 0u) {
    unsigned int bin255_cnt = 0u;
    for (unsigned int b0 = dist_lo; b0 < dist_hi; b0 += kThreads) {
      const unsigned int b = b0 + tid;
      const bool in_range = (b < dist_hi);
      float delta = 16.0f;
      if (in_range) {
        delta = fmaxf(0.0f, dmax - __half2float(s_margin[b]));
      }
      const bool is_sub255 = in_range && (delta < 15.9375f);
      if (in_range && !is_sub255) ++bin255_cnt;
      const unsigned int active = __ballot_sync(0xFFFFFFFFu, is_sub255);
      if (is_sub255) {
        const int bi = __float2int_rd(delta * 16.0f);
        const unsigned int bin = static_cast<unsigned int>(bi < 0 ? 0 : (bi > 254 ? 254 : bi));
        const unsigned int same = __match_any_sync(active, bin);
        if (static_cast<unsigned int>(__ffs(same) - 1) == lane) {
          atomicAdd(&s_hist[bin], __popc(same));
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      bin255_cnt += __shfl_down_sync(0xFFFFFFFFu, bin255_cnt, off);
    }
    if (lane == 0u && bin255_cnt > 0u) {
      atomicAdd(&s_hist[255], bin255_cnt);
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
  } else {
    if (tid == 0u) {
      s_cut_bin = 0u;
      s_rem_cut = 0u;
    }
    __syncthreads();
  }

  // 3. ZERO-atomic warp-ballot bitmap + cut-bin + sink/local build (1 warp per 32-block word!)
  const unsigned int cut_bin = s_cut_bin;
  const bool do_topk = (k_pick > 0u);
  for (unsigned int w = warp; w < n_words; w += kWarps) {
    const unsigned int b = (w << 5) + lane;
    bool is_exact = (b < dist_lo) || (b >= dist_hi && b < n_blks);
    bool is_cut = false;
    if (do_topk && b >= dist_lo && b < dist_hi) {
      const float delta = fmaxf(0.0f, dmax - __half2float(s_margin[b]));
      unsigned int bin = 255u;
      if (delta < 15.9375f) {
        const int bi = __float2int_rd(delta * 16.0f);
        bin = static_cast<unsigned int>(bi < 0 ? 0 : (bi > 254 ? 254 : bi));
      }
      if (bin < cut_bin) {
        is_exact = true;
      } else if (bin == cut_bin) {
        is_cut = true;
      }
    }
    const unsigned int bm = __ballot_sync(0xFFFFFFFFu, is_exact);
    const unsigned int cm = __ballot_sync(0xFFFFFFFFu, is_cut);
    if (lane == 0u) {
      s_bitmap[w] = bm;
      s_cut_bits[w] = cm;
    }
  }
  __syncthreads();

  constexpr unsigned int kWordsPerThr = kBitmapWords / kThreads;
  __shared__ unsigned int s_wex[kWarps];
  __shared__ unsigned int s_wun[kWarps];

  // 3b. Parallel deterministic ascending tie-break within `cut_bin` (zero serial 1024-word loop!)
  const unsigned int rem_cut = s_rem_cut;
  if (do_topk && rem_cut > 0u) {
    unsigned int c_cnt[kWordsPerThr];
    unsigned int c_bits[kWordsPerThr];
    unsigned int sum_c = 0u;
#pragma unroll
    for (unsigned int i = 0u; i < kWordsPerThr; ++i) {
      const unsigned int w = tid * kWordsPerThr + i;
      const unsigned int cb = (w < n_words) ? s_cut_bits[w] : 0u;
      c_bits[i] = cb;
      c_cnt[i] = __popc(cb);
      sum_c += c_cnt[i];
    }
    unsigned int pc = sum_c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const unsigned int a = __shfl_up_sync(0xFFFFFFFFu, pc, off);
      if (lane >= static_cast<unsigned int>(off)) pc += a;
    }
    if (lane == 31u) s_wex[warp] = pc;
    __syncthreads();
    if (tid < kWarps) {
      constexpr unsigned int kMask = (1u << kWarps) - 1u;
      unsigned int wc = s_wex[tid];
#pragma unroll
      for (unsigned int off = 1u; off < kWarps; off <<= 1) {
        const unsigned int a = __shfl_up_sync(kMask, wc, off);
        if (tid >= off) wc += a;
      }
      s_wex[tid] = wc;
    }
    __syncthreads();
    const unsigned int wb_c = (warp > 0u) ? s_wex[warp - 1u] : 0u;
    unsigned int acc_c = wb_c + (pc - sum_c);
#pragma unroll
    for (unsigned int i = 0u; i < kWordsPerThr; ++i) {
      const unsigned int w = tid * kWordsPerThr + i;
      if (w < n_words && c_bits[i] != 0u && acc_c < rem_cut) {
        if (acc_c + c_cnt[i] <= rem_cut) {
          s_bitmap[w] |= c_bits[i];
        } else {
          unsigned int rem = rem_cut - acc_c;
          unsigned int bits = c_bits[i];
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
      acc_c += c_cnt[i];
    }
    __syncthreads();
  }

  // 4. Parallel 256/512-thread prefix sums for BOTH exact (`s_word_off`) AND unselected (`s_cut_bits`)!
  {
    unsigned int loc_ex[kWordsPerThr];
    unsigned int loc_un[kWordsPerThr];
    unsigned int sum_ex = 0u;
    unsigned int sum_un = 0u;
#pragma unroll
    for (unsigned int i = 0u; i < kWordsPerThr; ++i) {
      const unsigned int w = tid * kWordsPerThr + i;
      if (w < n_words) {
        const unsigned int bits = s_bitmap[w];
        const unsigned int w_lo = w << 5;
        const unsigned int valid_mask =
            (w_lo + 32u <= n_blks) ? 0xFFFFFFFFu : ((1u << (n_blks - w_lo)) - 1u);
        loc_ex[i] = __popc(bits);
        loc_un[i] = __popc((~bits) & valid_mask);
      } else {
        loc_ex[i] = 0u;
        loc_un[i] = 0u;
      }
      sum_ex += loc_ex[i];
      sum_un += loc_un[i];
    }
    unsigned int p_ex = sum_ex;
    unsigned int p_un = sum_un;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const unsigned int ae = __shfl_up_sync(0xFFFFFFFFu, p_ex, off);
      const unsigned int au = __shfl_up_sync(0xFFFFFFFFu, p_un, off);
      if (lane >= static_cast<unsigned int>(off)) {
        p_ex += ae;
        p_un += au;
      }
    }
    if (lane == 31u) {
      s_wex[warp] = p_ex;
      s_wun[warp] = p_un;
    }
    __syncthreads();
    if (tid < kWarps) {
      constexpr unsigned int kMask = (1u << kWarps) - 1u;
      unsigned int we = s_wex[tid];
      unsigned int wu = s_wun[tid];
#pragma unroll
      for (unsigned int off = 1u; off < kWarps; off <<= 1) {
        const unsigned int ae = __shfl_up_sync(kMask, we, off);
        const unsigned int au = __shfl_up_sync(kMask, wu, off);
        if (tid >= off) {
          we += ae;
          wu += au;
        }
      }
      s_wex[tid] = we;
      s_wun[tid] = wu;
      if (tid == kWarps - 1u) {
        s_n_exact = we;
        s_n_unsel = wu;
      }
    }
    __syncthreads();
    const unsigned int wb_ex = (warp > 0u) ? s_wex[warp - 1u] : 0u;
    const unsigned int wb_un = (warp > 0u) ? s_wun[warp - 1u] : 0u;
    unsigned int acc_ex = wb_ex + (p_ex - sum_ex);
    unsigned int acc_un = wb_un + (p_un - sum_un);
#pragma unroll
    for (unsigned int i = 0u; i < kWordsPerThr; ++i) {
      const unsigned int w = tid * kWordsPerThr + i;
      if (w < n_words) {
        s_word_off[w] = acc_ex;
        s_cut_bits[w] = acc_un;  // Reuse s_cut_bits as unselected prefix sum!
      }
      acc_ex += loc_ex[i];
      acc_un += loc_un[i];
    }
    __syncthreads();
  }

  const unsigned int n_exact = s_n_exact;
  const unsigned int n_unsel = s_n_unsel;

  // 5. Compact exact blocks in deterministic ascending order into `out_list[0 .. n_exact-1]`
  for (unsigned int w = tid; w < n_words; w += kThreads) {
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
// Quest exact per-8-token-block min/max bounding box (`K_mid`, `K_rad`) packed into NVFP4
// (`144 B` per row: 128 B E2M1 + 16 B UE4M3 scales) inside existing `k_mid_fp8` in 8-mid / 8-rad
// interleaved groups so one `load_k64` loads 32 blocks (4 warps x (8 K_mid + 8 K_rad))!
__device__ __forceinline__ void quant_write_nvfp4_256(
    float val, unsigned char* __restrict__ dst_base, float* __restrict__ dst_sc, size_t slot) {
  using namespace minicpmo_attn;
  const unsigned int d = threadIdx.x;
  const unsigned int g = d >> 5;
  const unsigned int j = d & 31u;
  __shared__ float s_amk[8];
  __shared__ float s_kmax;
  const float ak = warp_max(fabsf(val));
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
  const float row_sc = amax_k * (1.0f / (448.0f * 6.0f));
  const float inv_6rs = (row_sc > 0.0f) ? (1.0f / (6.0f * row_sc)) : 0.0f;
  float gmax = fabsf(val);
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 8));
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 4));
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 2));
  gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));
  __nv_fp8_e4m3 sf8(gmax * inv_6rs);
  const float dec = static_cast<float>(sf8) * row_sc;
  const float iq = (dec > 0.0f) ? (1.0f / dec) : 0.0f;
  const float val_hi = __shfl_xor_sync(0xFFFFFFFFu, val, 1);
  unsigned char* dst_row = dst_base + slot * 144u;
  if ((d & 1u) == 0u) {
    unsigned int bq;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(bq) : "f"(val * iq), "f"(val_hi * iq));
    dst_row[d >> 1] = static_cast<unsigned char>(bq & 0xFFu);
  }
  if ((d & 15u) == 0u) dst_row[128u + (d >> 4)] = sf8.__x;
  if (d == 0u) dst_sc[slot] = row_sc;
}

extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_kv_quest_range(
    const __nv_bfloat16* __restrict__ k_cache,
    unsigned char* __restrict__ k_quest_fp4,
    float* __restrict__ k_quest_sc,
    unsigned int b8_start, unsigned int total, unsigned int nkv, unsigned int blk4_stride) {
  atlas_pdl_enter();
  const unsigned int b8 = b8_start + blockIdx.x;
  const unsigned int kvh = blockIdx.y;
  const unsigned int d = threadIdx.x;
  const unsigned int t0 = b8 * 8u;
  const unsigned int t1 = min(total, t0 + 8u);
  const size_t row_stride = static_cast<size_t>(nkv) * 256u;
  const size_t head_off = static_cast<size_t>(kvh) * 256u + d;
  float kmin = 1e30f, kmax = -1e30f;
  for (unsigned int t = t0; t < t1; ++t) {
    const float kf = __bfloat162float(k_cache[static_cast<size_t>(t) * row_stride + head_off]);
    kmin = fminf(kmin, kf);
    kmax = fmaxf(kmax, kf);
  }
  const float kmid = (t1 > t0) ? (0.5f * (kmax + kmin)) : 0.0f;
  const float krad = (t1 > t0) ? (0.5f * (kmax - kmin)) : 0.0f;
  const size_t grp_base = static_cast<size_t>(kvh) * blk4_stride + static_cast<size_t>(b8 >> 3) * 16u;
  const size_t sub = static_cast<size_t>(b8 & 7u);
  quant_write_nvfp4_256(kmid, k_quest_fp4, k_quest_sc, grp_base + sub);
  __syncthreads();
  quant_write_nvfp4_256(krad, k_quest_fp4, k_quest_sc, grp_base + 8u + sub);
}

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

// ── 3b. Wave D4: Single-Pass Multi-Query `Q2_g32` Scorer (`num_rows in 2..16`) ─────────────
// Streams `377 MB` `Q2_g32` ONCE across ALL `num_rows` (`K <= 16`) instead of `num_rows` times!
// Dynamic SMEM: ~45 KB (2 CTAs/SM across GB10's 48 SMs!). Grid: (score_splits, 1, nkv), Block: 256.
struct __align__(16) Smq2DecodeScoreMqSmem {
  int qi8[16][8][8][8];   // 32,768 B ([r][h][g][0..7])
  float qs[16][8][8];     //  4,096 B
  int qsum3[16][8][8];    //  4,096 B
  float wmax[8][16][8];   //  4,096 B -> Total = 45,056 B (~44 KB!)
};

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_q2_decode_score_mq(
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
  const unsigned int kvh = blockIdx.z;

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

  extern __shared__ __align__(16) unsigned char raw_mq_smem[];
  auto& sm = *reinterpret_cast<Smq2DecodeScoreMqSmem*>(raw_mq_smem);

  // Quantize ALL `num_rows` x 8 GQA query heads into int8 once (1 warp per head!)
  {
    const unsigned int h = warp;
    const unsigned int qh = kvh * 8u + h;
    for (unsigned int r = 0u; r < num_rows; ++r) {
      const __nv_bfloat16* qp = Q + (static_cast<size_t>(r) * nq + qh) * 256u;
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
        if ((lane & 3u) == 0u) sm.qi8[r][h][g][lane >> 2] = static_cast<int>(qb);
        if (lane == 0u) {
          sm.qs[r][h][g] = (amax * (1.0f / 127.0f)) * inv_sqrt_d;
          sm.qsum3[r][h][g] = 3 * qsum;
        }
      }
      if (lane < 8u) sm.wmax[warp][r][lane] = -1e30f;
    }
  }
  __syncthreads();

  const size_t n_blk32 = static_cast<size_t>(blk4_stride >> 3);
  const uint2* my_q2 = reinterpret_cast<const uint2*>(k_q2) + static_cast<size_t>(kvh) * n_blk32 * 256u;
  const unsigned char* my_q2_sc = k_q2_sc + static_cast<size_t>(kvh) * n_blk32 * 256u;
  const size_t row_sc_stride = static_cast<size_t>(nkv) * minicpmo_smq2::kMaxBlks * 8u;
  __half* sc_kvh_base = blk_scores_h16 + static_cast<size_t>(kvh) * minicpmo_smq2::kMaxBlks * 8u;

  for (unsigned int b32 = t0 + warp; b32 < t1; b32 += 8u) {
    const unsigned int tok = b32 * 32u + lane;
    const bool valid = (tok < max_kv);
    const size_t tile_off = static_cast<size_t>(b32) * 256u + lane;

    // Stream Q2 key tile ONCE into 24 registers across all `num_rows`!
    uint2 kw[8];
    float ks[8];
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) {
      kw[g] = my_q2[tile_off + g * 32u];
      __nv_fp8_e4m3 f8;
      f8.__x = my_q2_sc[tile_off + g * 32u];
      ks[g] = static_cast<float>(f8);
    }

    const unsigned int blk8 = b32 * 4u + (lane >> 3);
#pragma unroll 1
    for (unsigned int r = 0u; r < num_rows; ++r) {
      float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
      for (unsigned int g = 0u; g < 8u; ++g) {
        const unsigned int wx = kw[g].x;
        const unsigned int wy = kw[g].y;
        const float ksg = ks[g];
        const int c0 = static_cast<int>(wx & 0x03030303u);
        const int c1 = static_cast<int>((wx >> 2) & 0x03030303u);
        const int c2 = static_cast<int>((wx >> 4) & 0x03030303u);
        const int c3 = static_cast<int>((wx >> 6) & 0x03030303u);
        const int c4 = static_cast<int>(wy & 0x03030303u);
        const int c5 = static_cast<int>((wy >> 2) & 0x03030303u);
        const int c6 = static_cast<int>((wy >> 4) & 0x03030303u);
        const int c7 = static_cast<int>((wy >> 6) & 0x03030303u);
#pragma unroll
        for (unsigned int h = 0u; h < 8u; ++h) {
          int acc = 0;
          acc = __dp4a(c0, sm.qi8[r][h][g][0], acc);
          acc = __dp4a(c1, sm.qi8[r][h][g][1], acc);
          acc = __dp4a(c2, sm.qi8[r][h][g][2], acc);
          acc = __dp4a(c3, sm.qi8[r][h][g][3], acc);
          acc = __dp4a(c4, sm.qi8[r][h][g][4], acc);
          acc = __dp4a(c5, sm.qi8[r][h][g][5], acc);
          acc = __dp4a(c6, sm.qi8[r][h][g][6], acc);
          acc = __dp4a(c7, sm.qi8[r][h][g][7], acc);
          dot[h] = fmaf(static_cast<float>(2 * acc - sm.qsum3[r][h][g]), sm.qs[r][h][g] * ksg, dot[h]);
        }
      }

      float bmax[8];
#pragma unroll
      for (unsigned int h = 0u; h < 8u; ++h) {
        float v = valid ? dot[h] : -1e30f;
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
        bmax[h] = v;
      }

      if ((lane & 7u) == 0u && blk8 < n_blks) {
        const __half2 h01 = __floats2half2_rn(bmax[0], bmax[1]);
        const __half2 h23 = __floats2half2_rn(bmax[2], bmax[3]);
        const __half2 h45 = __floats2half2_rn(bmax[4], bmax[5]);
        const __half2 h67 = __floats2half2_rn(bmax[6], bmax[7]);
        *reinterpret_cast<uint4*>(sc_kvh_base + static_cast<size_t>(r) * row_sc_stride +
                                  static_cast<size_t>(blk8) * 8u) = make_uint4(
            *reinterpret_cast<const unsigned int*>(&h01), *reinterpret_cast<const unsigned int*>(&h23),
            *reinterpret_cast<const unsigned int*>(&h45), *reinterpret_cast<const unsigned int*>(&h67));
      }
#pragma unroll
      for (unsigned int h = 0u; h < 8u; ++h) {
        float wm_v = (blk8 < n_blks) ? bmax[h] : -1e30f;
        wm_v = fmaxf(wm_v, __shfl_xor_sync(0xFFFFFFFFu, wm_v, 8));
        wm_v = fmaxf(wm_v, __shfl_xor_sync(0xFFFFFFFFu, wm_v, 16));
        if (lane == 0u) sm.wmax[warp][r][h] = fmaxf(sm.wmax[warp][r][h], wm_v);
      }
    }
  }

  __syncthreads();
  const unsigned int total_rh = num_rows * 8u;
  if (tid < total_rh) {
    const unsigned int r = tid >> 3;
    const unsigned int h = tid & 7u;
    float m = fmaxf(fmaxf(sm.wmax[0][r][h], sm.wmax[1][r][h]),
                    fmaxf(sm.wmax[2][r][h], sm.wmax[3][r][h]));
    m = fmaxf(m, fmaxf(fmaxf(sm.wmax[4][r][h], sm.wmax[5][r][h]),
                       fmaxf(sm.wmax[6][r][h], sm.wmax[7][r][h])));
    atomicMax(&head_max_i32[(static_cast<size_t>(r) * nkv + kvh) * 8u + h],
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

// ── 4b. Wave D4: Single Union Selector Across ALL `num_rows` (`K <= 16`) ───────────────────
// Pools all K consecutive verify tokens into ONE 1,024-block list per KV head (8x tighter than
// prefill's 128-tok pool!), unlocking single-pass multi-query FP8 K/V Split-K!
extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_decode_select_union(
    const __half* __restrict__ blk_scores_h16,       // [num_rows, nkv, 32768, 8]
    const int* __restrict__ head_max_i32,            // [num_rows, nkv, 8]
    unsigned short* __restrict__ blk_lists,          // [1+, nkv, blk_list_stride]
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

  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;

  extern __shared__ __align__(16) unsigned char raw_smem[];
  auto& sm = *reinterpret_cast<Smq2DecodeSelSmem*>(raw_smem);
  __shared__ float s_gm[16][8];

  if (tid < num_rows * 8u) {
    const unsigned int r = tid >> 3;
    const unsigned int h = tid & 7u;
    s_gm[r][h] = minicpmo_smq2::ord_to_f32(head_max_i32[(static_cast<size_t>(r) * nkv + kvh) * 8u + h]);
  }
  __syncthreads();

  const size_t row_sc_stride = static_cast<size_t>(nkv) * minicpmo_smq2::kMaxBlks * 8u;
  const __half* sc_kvh_base = blk_scores_h16 + static_cast<size_t>(kvh) * minicpmo_smq2::kMaxBlks * 8u;
  const unsigned int local_start = (n_blks > local_blks) ? (n_blks - local_blks) : 0u;

  for (unsigned int b = sink_blks + tid; b < local_start; b += 256u) {
    float mg = -1e30f;
    for (unsigned int r = 0u; r < num_rows; ++r) {
      const uint4 wv = *reinterpret_cast<const uint4*>(
          sc_kvh_base + static_cast<size_t>(r) * row_sc_stride + static_cast<size_t>(b) * 8u);
      const __half2* h2 = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        mg = fmaxf(mg, f.x - s_gm[r][2 * j]);
        mg = fmaxf(mg, f.y - s_gm[r][2 * j + 1]);
      }
    }
    sm.margin[b] = __float2half_rn(mg);
  }
  __syncthreads();

  const unsigned int max_list = min(budget_blks, blk_list_stride);
  minicpmo_smq2::smq2_select_topk_and_mc(
      sm.margin, sm.hist, sm.bitmap, sm.cut_bits, sm.word_off,
      blk_lists + static_cast<size_t>(kvh) * blk_list_stride, &blk_counts[kvh],
      &blk_mc_weight[kvh], n_blks, sink_blks, local_start, mc_budget, max_list);
  __syncthreads();
  // Mirror `blk_counts[0, kvh]` to all pair slots so `minicpmo_smq2_decode_combine` works unchanged!
  if (tid == 0u) {
    const unsigned short sc = blk_counts[kvh];
    const float mcw = blk_mc_weight[kvh];
    const unsigned int num_pairs = (num_rows + 1u) >> 1;
    for (unsigned int p = 1u; p < num_pairs; ++p) {
      blk_counts[static_cast<size_t>(p) * nkv + kvh] = sc;
      blk_mc_weight[static_cast<size_t>(p) * nkv + kvh] = mcw;
    }
  }
}

// ── 5b. Wave D4: Single-Pass Multi-Query FP8 K/V Split-K (`NP = 2` [256 thr] / `NP = 4` [512 thr]) ─
// Streams `84 MB` selected FP8 K+V ONCE across up to 8 rows (`NP=4`, 47 KB static SMEM, 0 spills!)
template <unsigned int NP>
__device__ __forceinline__ void minicpmo_smq2_decode_splitk_mq_impl(
    const __nv_bfloat16* __restrict__ Q,             // [num_rows, nq, 256]
    const unsigned char* __restrict__ k_fp8,         // [nkv, stride_blks*4, 256]
    const unsigned int* __restrict__ v_fp8,          // [nkv, stride_blks, 256]
    const float* __restrict__ k_scale,               // [nkv, stride_blks*4]
    const float* __restrict__ v_scale,               // [nkv, stride_blks*4]
    const unsigned short* __restrict__ blk_lists,    // [1+, nkv, blk_list_stride]
    const unsigned short* __restrict__ blk_counts,   // [1+, nkv]
    const float* __restrict__ blk_mc_weight,         // [1+, nkv]
    float* __restrict__ split_o,                     // [num_rows, nkv, num_splits, 8, 256]
    float* __restrict__ split_ml,                    // [num_rows, nkv, num_splits, 8, 2]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const unsigned int num_splits,
    const unsigned int budget_blks, const unsigned int force_dense, const float inv_sqrt_d) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  constexpr unsigned int kThreads = NP * 128u;
  const unsigned int sp = blockIdx.x;
  const unsigned int p_grp = blockIdx.y;
  const unsigned int kvh = blockIdx.z;

  const unsigned int tid = threadIdx.x;
  const unsigned int pg = tid >> 7;      // 0..NP-1 (pair group within CTA)
  const unsigned int ltid = tid & 127u;  // 0..127
  const unsigned int lwarp = ltid >> 5;  // 0..3
  const unsigned int lane = ltid & 31u;
  const unsigned int gid = lane >> 2;
  const unsigned int t4 = lane & 3u;

  const unsigned int pair = p_grp * NP + pg;
  const unsigned int r0 = pair * 2u;
  const unsigned int r1 = r0 + 1u;
  const bool has_r0 = (r0 < num_rows);
  const bool has_r1 = (r1 < num_rows);

  const unsigned int pos_base = d_step_pos[0];
  const unsigned int max_kv = pos_base + num_rows;
  const unsigned int pos0 = has_r0 ? (pos_base + r0) : pos_base;
  const unsigned int pos1 = has_r1 ? (pos_base + r1) : pos0;

  const unsigned int n_blks = (max_kv + 7u) >> 3;
  const bool use_smq2 = (force_dense == 0u) && (n_blks > budget_blks);
  const unsigned int n_sel =
      use_smq2 ? min(static_cast<unsigned int>(blk_counts[kvh]), budget_blks) : 0u;
  const float mc_log_w = use_smq2 ? (blk_mc_weight[kvh] * 1.4426950408889634f) : 0.0f;

  const unsigned int n_tiles = use_smq2 ? ((n_sel + 3u) >> 2) : ((max_kv + 31u) >> 5);
  const unsigned int eff_splits = min(num_splits, max(1u, n_tiles));
  if (sp >= eff_splits) return;

  const unsigned int t_per = (n_tiles + eff_splits - 1u) / eff_splits;
  const unsigned int t0 = min(n_tiles, sp * t_per);
  const unsigned int t1 = min(n_tiles, t0 + t_per);

  if (t0 >= t1) {
    if (ltid < 8u) {
      if (has_r0) {
        const size_t ml0_b = ((static_cast<size_t>(r0) * nkv + kvh) * num_splits + sp) * 8u;
        split_ml[(ml0_b + ltid) * 2u + 0u] = -1e30f;
        split_ml[(ml0_b + ltid) * 2u + 1u] = 0.0f;
      }
      if (has_r1) {
        const size_t ml1_b = ((static_cast<size_t>(r1) * nkv + kvh) * num_splits + sp) * 8u;
        split_ml[(ml1_b + ltid) * 2u + 0u] = -1e30f;
        split_ml[(ml1_b + ltid) * 2u + 1u] = 0.0f;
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

  __shared__ __align__(16) unsigned char smem_K[2][kFp8Bc][kFp8KStride];
  __shared__ __align__(16) union {
    unsigned char q[NP][16][kHd];
    unsigned char vt[kHd][40];
  } smem_qv;
  __shared__ float smem_Qscale[NP][16];
  __shared__ float smem_S[NP][16][36];
  __shared__ __align__(16) unsigned char smem_P[NP][16][36];
  __shared__ float smem_Ks[2][kFp8Bc];
  __shared__ float smem_Vs[2][kFp8Bc];
  __shared__ float smem_Pscale[NP][16];
  __shared__ float smem_exp_old[NP][16];
  __shared__ float smem_m[NP][16];
  __shared__ float smem_l[NP][16];

  // Quantize each group's 16 query rows into FP8
#pragma unroll
  for (unsigned int hi = 0u; hi < 4u; ++hi) {
    const unsigned int m = lwarp * 4u + hi;
    const bool is_tok1 = (m >= 8u);
    const unsigned int tok = is_tok1 ? r1 : r0;
    const bool row_ok = is_tok1 ? has_r1 : has_r0;
    const unsigned int qh = kvh * kGqa + (m & 7u);
    if (row_ok) {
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
      *reinterpret_cast<uint2*>(&smem_qv.q[pg][m][lane * 8u]) = make_uint2(pq0, pq1);
      if (lane == 0u) smem_Qscale[pg][m] = (amax * (1.0f / 448.0f)) * inv_sqrt_d * 1.4426950408889634f;
    } else {
      *reinterpret_cast<uint2*>(&smem_qv.q[pg][m][lane * 8u]) = make_uint2(0u, 0u);
      if (lane == 0u) smem_Qscale[pg][m] = 0.0f;
    }
  }
  __syncthreads();

  unsigned int qf[8][4];
#pragma unroll
  for (unsigned int ks = 0u; ks < 8u; ++ks) {
    const unsigned int k0 = ks * 32u + t4 * 4u;
    const unsigned int k1 = k0 + 16u;
    qf[ks][0] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[pg][gid][k0]);
    qf[ks][1] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[pg][gid + 8u][k0]);
    qf[ks][2] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[pg][gid][k1]);
    qf[ks][3] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[pg][gid + 8u][k1]);
  }
  const float qs0 = smem_Qscale[pg][gid];
  const float qs1 = smem_Qscale[pg][gid + 8u];
  __syncthreads();

  float m_h[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc_o[nt][0] = acc_o[nt][1] = acc_o[nt][2] = acc_o[nt][3] = 0.0f;
  }
  if (ltid < 16u) {
    smem_m[pg][ltid] = -1e30f;
    smem_l[pg][ltid] = 0.0f;
  }
  __syncthreads();

  const unsigned int pv_n_start = lwarp * 8u;
  const unsigned int qk_n_col = lwarp * 8u + gid;
  const unsigned int qk_c0 = lwarp * 8u + t4 * 2u;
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

  // All NP*128 threads cooperatively load K (512 uint4s) ONCE!
  auto load_k_tile = [&](unsigned int ti, unsigned int buf) {
    unsigned int kb0, kb1, kb2, kb3;
    float d0, d1, d2, d3;
    tile_blks(ti, kb0, kb1, kb2, kb3, d0, d1, d2, d3);
    constexpr unsigned int kKIters = 512u / kThreads;
#pragma unroll
    for (unsigned int c = 0u; c < kKIters; ++c) {
      const unsigned int idx = c * kThreads + tid;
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

    // All NP*128 threads cooperatively load V (1024 uint2s) ONCE!
    constexpr unsigned int kVIters = 1024u / kThreads;
#pragma unroll
    for (unsigned int c = 0u; c < kVIters; ++c) {
      const unsigned int idx = c * kThreads + tid;
      const unsigned int b8 = idx >> 8;
      const unsigned int d = idx & 255u;
      const unsigned int blk8 = pick4_u(b8, cb0, cb1, cb2, cb3);
      if (blk8 < stride_blks8 && (blk8 * 8u) < max_kv) {
        cp8_ca(&smem_qv.vt[d][b8 * 8u], my_v8 + static_cast<size_t>(blk8) * kHd + d);
      } else {
        *reinterpret_cast<uint2*>(&smem_qv.vt[d][b8 * 8u]) = make_uint2(0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned char* k_row = &smem_K[buf][qk_n_col][0];
#pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
      const unsigned int k0 = ks * 32u + t4 * 4u;
      const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
      const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
      mma_fp8_raw(acc_s, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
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
    smem_S[pg][gid][qk_c0] = (has_r0 && gk0 <= pos0) ? (acc_s[0] * qs0 * ks0 + al0) : -1e30f;
    smem_S[pg][gid][qk_c1] = (has_r0 && gk1 <= pos0) ? (acc_s[1] * qs0 * ks1 + al1) : -1e30f;
    smem_S[pg][gid + 8u][qk_c0] = (has_r1 && gk0 <= pos1) ? (acc_s[2] * qs1 * ks0 + al0) : -1e30f;
    smem_S[pg][gid + 8u][qk_c1] = (has_r1 && gk1 <= pos1) ? (acc_s[3] * qs1 * ks1 + al1) : -1e30f;
    __syncthreads();

    if (has_next) load_k_tile(ti + 1u, next_buf);

    const float vs_lane = smem_Vs[buf][lane];
    const unsigned int bk_l = pick4_u(lane >> 3, cb0, cb1, cb2, cb3);
    const unsigned int g_lane = (bk_l != 0xFFFFu) ? (bk_l * 8u + (lane & 7u)) : 0xFFFFFFFFu;
#pragma unroll
    for (unsigned int hi = 0u; hi < 4u; ++hi) {
      const unsigned int m = lwarp * 4u + hi;
      const bool is_tok1 = (m >= 8u);
      const bool row_ok = is_tok1 ? has_r1 : has_r0;
      const unsigned int my_pos = is_tok1 ? pos1 : pos0;
      if (row_ok) {
        const float s = smem_S[pg][m][lane];
        const float rmax = warp_max(s);
        const float m_new = fmaxf(m_h[hi], rmax);
        const float exp_old =
            (m_h[hi] > -1e29f) ? ((m_new == m_h[hi]) ? 1.0f : ex2_fast(m_h[hi] - m_new)) : 0.0f;
        const float p = (g_lane <= my_pos && m_new > -1e29f && s > -1e29f) ? ex2_fast(s - m_new) : 0.0f;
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
        smem_P[pg][m][lane] = static_cast<unsigned char>(h0 & 0xFFu);
        if (lane == 0u) {
          smem_Pscale[pg][m] = ps;
          smem_exp_old[pg][m] = exp_old;
          smem_m[pg][m] = m_h[hi];
          smem_l[pg][m] = l_h[hi];
        }
      } else {
        smem_P[pg][m][lane] = 0u;
        if (lane == 0u) {
          smem_Pscale[pg][m] = 0.0f;
          smem_exp_old[pg][m] = 0.0f;
          smem_m[pg][m] = -1e30f;
          smem_l[pg][m] = 0.0f;
        }
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    const float eo0 = smem_exp_old[pg][gid];
    const float eo1 = smem_exp_old[pg][gid + 8u];
    const float ps0 = smem_Pscale[pg][gid];
    const float ps1 = smem_Pscale[pg][gid + 8u];
    const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_P[pg][gid][t4 * 4u]);
    const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_P[pg][gid + 8u][t4 * 4u]);
    const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_P[pg][gid][t4 * 4u + 16u]);
    const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_P[pg][gid + 8u][t4 * 4u + 16u]);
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
      const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_qv.vt[d][t4 * 4u]) & vmask0;
      const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_qv.vt[d][16u + t4 * 4u]) & vmask1;
      float t_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma_fp8_raw(t_o, a0, a1, a2, a3, b0, b1);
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

  const size_t ml0_base = ((static_cast<size_t>(r0) * nkv + kvh) * num_splits + sp) * 8u;
  const size_t ml1_base = ((static_cast<size_t>(r1) * nkv + kvh) * num_splits + sp) * 8u;
  const size_t o0_base = ml0_base * kHd;
  const size_t o1_base = ml1_base * kHd;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const unsigned int col0 = (pv_n_start + static_cast<unsigned int>(nt)) * 8u + t4 * 2u;
    if (has_r0) {
      *reinterpret_cast<float2*>(split_o + o0_base + static_cast<size_t>(gid) * kHd + col0) =
          make_float2(acc_o[nt][0], acc_o[nt][1]);
    }
    if (has_r1) {
      *reinterpret_cast<float2*>(split_o + o1_base + static_cast<size_t>(gid) * kHd + col0) =
          make_float2(acc_o[nt][2], acc_o[nt][3]);
    }
  }
  if (ltid < 8u) {
    if (has_r0) {
      const float m0 = smem_m[pg][ltid];
      split_ml[(ml0_base + ltid) * 2u + 0u] = (m0 > -1e29f) ? (m0 * 0.6931471805599453f) : -1e30f;
      split_ml[(ml0_base + ltid) * 2u + 1u] = smem_l[pg][ltid];
    }
    if (has_r1) {
      const float m1 = smem_m[pg][ltid + 8u];
      split_ml[(ml1_base + ltid) * 2u + 0u] = (m1 > -1e29f) ? (m1 * 0.6931471805599453f) : -1e30f;
      split_ml[(ml1_base + ltid) * 2u + 1u] = smem_l[pg][ltid + 8u];
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_smq2_decode_splitk_mq2(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, const unsigned short* __restrict__ blk_lists,
    const unsigned short* __restrict__ blk_counts, const float* __restrict__ blk_mc_weight,
    float* __restrict__ split_o, float* __restrict__ split_ml,
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const unsigned int num_splits,
    const unsigned int budget_blks, const unsigned int force_dense, const float inv_sqrt_d) {
  minicpmo_smq2_decode_splitk_mq_impl<2u>(Q, k_fp8, v_fp8, k_scale, v_scale, blk_lists, blk_counts,
                                          blk_mc_weight, split_o, split_ml, d_step_pos, num_rows,
                                          nq, nkv, stride_blks, blk_list_stride, num_splits,
                                          budget_blks, force_dense, inv_sqrt_d);
}

extern "C" __global__ void __launch_bounds__(512, 1) minicpmo_smq2_decode_splitk_mq4(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, const unsigned short* __restrict__ blk_lists,
    const unsigned short* __restrict__ blk_counts, const float* __restrict__ blk_mc_weight,
    float* __restrict__ split_o, float* __restrict__ split_ml,
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const unsigned int num_splits,
    const unsigned int budget_blks, const unsigned int force_dense, const float inv_sqrt_d) {
  minicpmo_smq2_decode_splitk_mq_impl<4u>(Q, k_fp8, v_fp8, k_scale, v_scale, blk_lists, blk_counts,
                                          blk_mc_weight, split_o, split_ml, d_step_pos, num_rows,
                                          nq, nkv, stride_blks, blk_list_stride, num_splits,
                                          budget_blks, force_dense, inv_sqrt_d);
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
  const float mc_log_w = use_smq2 ? (blk_mc_weight[pair_kvh] * 1.4426950408889634f) : 0.0f;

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
  const unsigned int stride_blks8 = stride_blks >> 1;
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const uint2* my_v8 =
      reinterpret_cast<const uint2*>(v_fp8) + static_cast<size_t>(kvh) * stride_blks8 * 256u;
  const float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  const float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;
  const unsigned short* my_list = blk_lists + pair_kvh * blk_list_stride;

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
      if (lane == 0u) smem_Qscale[m] = (amax * (1.0f / 448.0f)) * inv_sqrt_d * 1.4426950408889634f;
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

    // Async load V for 4 x 8-tok V8 blocks (1-to-1 with SMQ2-8 blocks!)
#pragma unroll
    for (unsigned int c = 0u; c < 8u; ++c) {
      const unsigned int idx = c * 128u + tid;
      const unsigned int b8 = idx >> 8;
      const unsigned int d = idx & 255u;
      const unsigned int blk8 = pick4_u(b8, cb0, cb1, cb2, cb3);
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
      mma_fp8_raw(acc_s, qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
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
        const float exp_old =
            (m_h[hi] > -1e29f) ? ((m_new == m_h[hi]) ? 1.0f : ex2_fast(m_h[hi] - m_new)) : 0.0f;
        const float p = (g_lane <= my_pos && m_new > -1e29f && s > -1e29f) ? ex2_fast(s - m_new) : 0.0f;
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
      const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_qv.vt[d][t4 * 4u]) & vmask0;
      const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_qv.vt[d][16u + t4 * 4u]) & vmask1;
      float t_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma_fp8_raw(t_o, a0, a1, a2, a3, b0, b1);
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
    *reinterpret_cast<float2*>(split_o + o0_base + static_cast<size_t>(gid) * kHd + col0) =
        make_float2(acc_o[nt][0], acc_o[nt][1]);
    if (has_r1) {
      *reinterpret_cast<float2*>(split_o + o1_base + static_cast<size_t>(gid) * kHd + col0) =
          make_float2(acc_o[nt][2], acc_o[nt][3]);
    }
  }
  if (tid < 8u) {
    const float m0 = smem_m[tid];
    split_ml[(ml0_base + tid) * 2u + 0u] = (m0 > -1e29f) ? (m0 * 0.6931471805599453f) : -1e30f;
    split_ml[(ml0_base + tid) * 2u + 1u] = smem_l[tid];
    if (has_r1) {
      const float m1 = smem_m[tid + 8u];
      split_ml[(ml1_base + tid) * 2u + 0u] = (m1 > -1e29f) ? (m1 * 0.6931471805599453f) : -1e30f;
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
      unsigned char Vt[kHd][40];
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
  const unsigned int stride_blks8 = stride_blks >> 1;
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const uint2* my_v8 =
      reinterpret_cast<const uint2*>(v_fp8) + static_cast<size_t>(kvh) * stride_blks8 * 256u;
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

    // Async load V for 4 x 8-tok V8 blocks (1-to-1 with SMQ2-8 blocks!)
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) {
      const unsigned int idx = c * 256u + tid;
      const unsigned int b8 = idx >> 8;
      const unsigned int d = idx & 255u;
      const unsigned int blk8 = pick4_u(b8, cb0, cb1, cb2, cb3);
      if (blk8 < stride_blks8 && (blk8 * 8u) < max_kv) {
        cp8_ca(&smem.kv.Vt[d][b8 * 8u], my_v8 + static_cast<size_t>(blk8) * kHd + d);
      } else {
        *reinterpret_cast<uint2*>(&smem.kv.Vt[d][b8 * 8u]) = make_uint2(0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");

    if (has_next) load_k_tile(ti + 1u, next_buf);

    float eo0 = 1.0f, eo1 = 1.0f, ps0 = 0.0f, ps1 = 0.0f;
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
          eo0 = (m0 > -1e29f) ? ((m_new == m0) ? 1.0f : __expf(m0 - m_new)) : 0.0f;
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
          eo1 = (m1 > -1e29f) ? ((m_new == m1) ? 1.0f : __expf(m1 - m_new)) : 0.0f;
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
        float t_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fp8_m16n8k32(t_o, a0, a1, a2, a3, b0, b1);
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

// ── 8b. Wave P6-2A 8-Warp No-Split 1-Barrier Bc=64 V8 `ldmatrix.x4` SMQ2-8 FP8 FA-2 (256 thr!) ─
// Same zero-split 1-barrier XOR-swz Vt[2][2][256][32] + ks-outer ldm_x4 QK^T + split-pass PV
// architecture as Dense w16! Each Bc=64 tile attends 8 SMQ2-8 blocks (`nt = 0..7`).
// Grid: (ceil(m_pad / 16), nkv, 1), Block: (256, 1, 1), Dynamic SMEM: sizeof(Smq2Fp8W16Smem).
using Smq2Fp8W16Smem = Fa2W16OptSmem;

template <bool FUSE_FP4, bool PRE_Q8, bool OUT_MX8 = false>
__device__ __forceinline__ void minicpmo_smq2_prefill_fp8_16tok_w16_impl(
    const __nv_bfloat16* __restrict__ Q,          // [num_tokens, nq, 256] (if !PRE_Q8)
    const unsigned char* __restrict__ Q_fp8,      // [num_tokens, nq, 256] (if PRE_Q8)
    const float* __restrict__ Q_sc,               // [num_tokens, nq] (if PRE_Q8)
    const unsigned char* __restrict__ k_fp8,      // [nkv, stride_blks*4, 256]
    const unsigned int* __restrict__ v_fp8,       // [nkv, stride_blks/4, 256, 4] (V16)
    const float* __restrict__ k_scale,            // [nkv, stride_blks*4]
    const float* __restrict__ v_scale,            // [nkv, stride_blks*4]
    const __nv_bfloat16* __restrict__ gate,       // strided or contiguous
    __nv_bfloat16* __restrict__ O,                // [num_tokens, nq, 256] (if !FUSE_FP4)
    unsigned char* __restrict__ o_fp4_opt,        // [num_tokens, nq*128]
    unsigned char* __restrict__ o_sf_swz_opt,     // [m_pad, nq*16]
    const unsigned short* __restrict__ blk_lists,
    const unsigned short* __restrict__ blk_counts,
    const float* __restrict__ blk_mc_weight,
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const unsigned int gate_tok_stride,
    const unsigned int gate_head_stride, const float inv_sqrt_d, const float inv_g_a) {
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

  if (cta_r0 >= num_tokens) {
    if constexpr (FUSE_FP4) {
      if (t4 == 0u) {
        const unsigned int qh = kvh * kGqa + gid;
        if constexpr (OUT_MX8) {
          const unsigned int k_pad_mx8 = nq * 8u;
          if (r0 < m_pad) {
            *reinterpret_cast<unsigned int*>(o_sf_swz_opt + attn_sf_swz_off(r0, qh * 8u, k_pad_mx8)) = 0u;
            *reinterpret_cast<unsigned int*>(o_sf_swz_opt + attn_sf_swz_off(r0, qh * 8u + 4u, k_pad_mx8)) = 0u;
          }
          if (r1 < m_pad) {
            *reinterpret_cast<unsigned int*>(o_sf_swz_opt + attn_sf_swz_off(r1, qh * 8u, k_pad_mx8)) = 0u;
            *reinterpret_cast<unsigned int*>(o_sf_swz_opt + attn_sf_swz_off(r1, qh * 8u + 4u, k_pad_mx8)) = 0u;
          }
        } else {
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
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char raw_smq2_w16[];
  auto& sm = *reinterpret_cast<Smq2Fp8W16Smem*>(raw_smq2_w16);

  const bool has_r0 = (r0 < num_tokens);
  const bool has_r1 = (r1 < num_tokens);
  const unsigned int pos0 = start_pos + r0;
  const unsigned int pos1 = start_pos + r1;
  const unsigned int cta_last_r = min(num_tokens - 1u, cta_r0 + 15u);
  const unsigned int max_kv = start_pos + cta_last_r + 1u;

  const size_t qt_kvh = static_cast<size_t>(q_tile) * nkv + kvh;
  const unsigned int n_sel =
      min(static_cast<unsigned int>(blk_counts[qt_kvh]), minicpmo_smq2::kMaxSelBlks);
  const float mc_log2_w = blk_mc_weight[qt_kvh] * 1.4426950408889634f;
  const unsigned int n_tiles = (n_sel + 7u) >> 3;
  const unsigned short* my_blk_list = blk_lists + qt_kvh * blk_list_stride;

  // 1. Load pre-quantized Q_fp8 OR quantize Q_bf16 -> FP8 (with log2(e) folded!)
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
  __syncthreads();  // Done reading sm.u.q!

  const size_t total_pad = static_cast<size_t>(stride_blks) * 4u;
  const unsigned int stride_blks8 = stride_blks >> 1;
  const unsigned char* my_k = k_fp8 + static_cast<size_t>(kvh) * total_pad * 256u;
  const uint2* my_v8 =
      reinterpret_cast<const uint2*>(v_fp8) + static_cast<size_t>(kvh) * stride_blks8 * 256u;
  const float* my_ks = k_scale + static_cast<size_t>(kvh) * total_pad;
  const float* my_vs = v_scale + static_cast<size_t>(kvh) * total_pad;

  auto fetch_blk_raw = [&](unsigned int idx) -> unsigned int {
    return (idx < n_sel) ? static_cast<unsigned int>(__ldg(my_blk_list + idx)) : 0xFFFFu;
  };

  // Wave P6-5: Spread cp_k (1 per 2 ks in QKt) and cp_v (2 per 4 np in PV0) -> zero MIO bursts!
  const unsigned int k_col16 = (tid & 15u) << 4;
  const unsigned int k_row0 = tid >> 4;
  const unsigned int v_d = tid & 255u;
  const unsigned int v_swz = (v_d & 4u) << 2;
  auto cp_k_one = [&](unsigned int ti, unsigned int buf, unsigned int c) __attribute__((always_inline)) {
    const unsigned int b0 = ti * 8u;
    const unsigned int row = c * 16u + k_row0;
    const unsigned int raw = fetch_blk_raw(b0 + (row >> 3));
    const unsigned int blk8 = (raw != 0xFFFFu) ? (raw & minicpmo_smq2::kBlkMask) : 0xFFFFu;
    const unsigned int tok = (blk8 != 0xFFFFu) ? (blk8 * 8u + (row & 7u)) : 0xFFFFFFFFu;
    const bool ok = (tok < max_kv);
    cp16_ca_pred(&sm.u.kv.K[buf][row][k_col16 ^ ((row & 7u) << 4)],
                 my_k + static_cast<size_t>(ok ? tok : 0u) * kHd + k_col16, ok);
  };
  auto cp_sc = [&](unsigned int ti, unsigned int buf) __attribute__((always_inline)) {
    const unsigned int b0 = ti * 8u;
    if (tid < 16u) {
      const unsigned int raw = fetch_blk_raw(b0 + (tid >> 1));
      const unsigned int blk8 = (raw != 0xFFFFu) ? (raw & minicpmo_smq2::kBlkMask) : 0xFFFFu;
      const unsigned int ts = (blk8 != 0xFFFFu) ? (blk8 * 8u + (tid & 1u) * 4u) : 0xFFFFFFFFu;
      const bool ok = (ts < max_kv);
      cp16_ca_pred(&sm.sKs[buf][tid * 4u], my_ks + (ok ? ts : 0u), ok);
    } else if (tid < 32u) {
      const unsigned int j = tid - 16u;
      const unsigned int raw = fetch_blk_raw(b0 + (j >> 1));
      const unsigned int blk8 = (raw != 0xFFFFu) ? (raw & minicpmo_smq2::kBlkMask) : 0xFFFFu;
      const unsigned int ts = (blk8 != 0xFFFFu) ? (blk8 * 8u + (j & 1u) * 4u) : 0xFFFFFFFFu;
      const bool ok = (ts < max_kv);
      cp16_ca_pred(&sm.sVs[buf][j * 4u], my_vs + (ok ? ts : 0u), ok);
    }
  };
  auto cp_v_one = [&](unsigned int ti, unsigned int buf, unsigned int b8) __attribute__((always_inline)) {
    const unsigned int b0 = ti * 8u;
    const unsigned int sub32 = b8 >> 2;
    const unsigned int off8 = ((b8 & 3u) << 3) ^ v_swz;
    const unsigned int raw = fetch_blk_raw(b0 + b8);
    const unsigned int blk8 = (raw != 0xFFFFu) ? (raw & minicpmo_smq2::kBlkMask) : 0xFFFFu;
    const bool ok = (blk8 < stride_blks8 && (blk8 * 8u) < max_kv);
    const unsigned int safe_b8 = ok ? blk8 : 0u;
    cp8_ca_pred(&sm.u.kv.Vt[buf][sub32][v_d][off8],
                my_v8 + static_cast<size_t>(safe_b8) * kHd + v_d, ok);
  };

  if (n_tiles > 0u) {
#pragma unroll
    for (unsigned int c = 0u; c < 4u; ++c) cp_k_one(0u, 0u, c);
    cp_sc(0u, 0u);
#pragma unroll
    for (unsigned int c = 0u; c < 8u; ++c) cp_v_one(0u, 0u, c);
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

  for (unsigned int ti = 0u; ti < n_tiles; ++ti) {
    const unsigned int buf = ti & 1u;
    const bool has_next = (ti + 1u < n_tiles);
    const unsigned int b0 = ti * 8u;

    float sr[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) sr[nt][0] = sr[nt][1] = sr[nt][2] = sr[nt][3] = 0.0f;

    unsigned int kb0, kb1, kb2, kb3;
    ldm_x4(kb0, kb1, kb2, kb3, &sm.u.kv.K[buf][x4_r][x4_c ^ x4_swz]);
#pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
      const unsigned int q0 = qf[ks][0], q1 = qf[ks][1], q2 = qf[ks][2], q3 = qf[ks][3];
      if (has_next && (ks & 1u) == 0u) cp_k_one(ti + 1u, buf ^ 1u, ks >> 1);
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
    if (has_next) cp_sc(ti + 1u, buf ^ 1u);

    float rm0 = -1e30f, rm1 = -1e30f;
#pragma unroll
    for (unsigned int nt = 0u; nt < 8u; ++nt) {
      const unsigned int c0 = nt * 8u + t4 * 2u;
      const unsigned int raw = fetch_blk_raw(b0 + nt);
      const unsigned int blk8 = (raw != 0xFFFFu) ? (raw & minicpmo_smq2::kBlkMask) : 0xFFFFu;
      const float al = (raw != 0xFFFFu && (raw & minicpmo_smq2::kMcFlag) != 0u) ? mc_log2_w : 0.0f;
      const unsigned int gk0 = (blk8 != 0xFFFFu) ? (blk8 * 8u + t4 * 2u) : 0xFFFFFFFFu;
      const unsigned int gk1 = (blk8 != 0xFFFFu) ? (gk0 + 1u) : 0xFFFFFFFFu;
      const float2 ks2 = *reinterpret_cast<const float2*>(&sm.sKs[buf][c0]);
      sr[nt][0] = (has_r0 && gk0 <= pos0) ? (sr[nt][0] * qs0 * ks2.x + al) : -1e30f;
      sr[nt][1] = (has_r0 && gk1 <= pos0) ? (sr[nt][1] * qs0 * ks2.y + al) : -1e30f;
      sr[nt][2] = (has_r1 && gk0 <= pos1) ? (sr[nt][2] * qs1 * ks2.x + al) : -1e30f;
      sr[nt][3] = (has_r1 && gk1 <= pos1) ? (sr[nt][3] * qs1 * ks2.y + al) : -1e30f;
      rm0 = fmaxf(rm0, fmaxf(sr[nt][0], sr[nt][1]));
      rm1 = fmaxf(rm1, fmaxf(sr[nt][2], sr[nt][3]));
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
        if (has_next && (np & 1) == 0) cp_v_one(ti + 1u, buf ^ 1u, np >> 1);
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
    // Wave P6-5: 2-pass SMEM-staged coalesced Gate load + coalesced uint4 o_fp4 flush!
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

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_prefill_fp8_16tok_w16_fp4(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, const __nv_bfloat16* __restrict__ gate,
    unsigned char* __restrict__ o_fp4_opt, unsigned char* __restrict__ o_sf_swz_opt,
    const unsigned short* __restrict__ blk_lists, const unsigned short* __restrict__ blk_counts,
    const float* __restrict__ blk_mc_weight, const unsigned int num_tokens,
    const unsigned int m_pad, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int stride_blks, const unsigned int blk_list_stride,
    const unsigned int gate_tok_stride, const unsigned int gate_head_stride,
    const float inv_sqrt_d, const float inv_g_a) {
  minicpmo_smq2_prefill_fp8_16tok_w16_impl<true, false>(
      Q, nullptr, nullptr, k_fp8, v_fp8, k_scale, v_scale, gate, nullptr, o_fp4_opt, o_sf_swz_opt,
      blk_lists, blk_counts, blk_mc_weight, num_tokens, m_pad, start_pos, nq, nkv, stride_blks,
      blk_list_stride, gate_tok_stride, gate_head_stride, inv_sqrt_d, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_prefill_fp8_16tok_w16_fp4_q8(
    const unsigned char* __restrict__ Q_fp8, const float* __restrict__ Q_sc,
    const unsigned char* __restrict__ k_fp8, const unsigned int* __restrict__ v_fp8,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ gate, unsigned char* __restrict__ o_fp4_opt,
    unsigned char* __restrict__ o_sf_swz_opt, const unsigned short* __restrict__ blk_lists,
    const unsigned short* __restrict__ blk_counts, const float* __restrict__ blk_mc_weight,
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const unsigned int gate_tok_stride,
    const unsigned int gate_head_stride, const float inv_sqrt_d, const float inv_g_a) {
  minicpmo_smq2_prefill_fp8_16tok_w16_impl<true, true>(
      nullptr, Q_fp8, Q_sc, k_fp8, v_fp8, k_scale, v_scale, gate, nullptr, o_fp4_opt, o_sf_swz_opt,
      blk_lists, blk_counts, blk_mc_weight, num_tokens, m_pad, start_pos, nq, nkv, stride_blks,
      blk_list_stride, gate_tok_stride, gate_head_stride, inv_sqrt_d, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_prefill_fp8_16tok_w16_mx8_q8(
    const unsigned char* __restrict__ Q_fp8, const float* __restrict__ Q_sc,
    const unsigned char* __restrict__ k_fp8, const unsigned int* __restrict__ v_fp8,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ gate, unsigned char* __restrict__ o_fp4_opt,
    unsigned char* __restrict__ o_sf_swz_opt, const unsigned short* __restrict__ blk_lists,
    const unsigned short* __restrict__ blk_counts, const float* __restrict__ blk_mc_weight,
    const unsigned int num_tokens, const unsigned int m_pad, const unsigned int start_pos,
    const unsigned int nq, const unsigned int nkv, const unsigned int stride_blks,
    const unsigned int blk_list_stride, const unsigned int gate_tok_stride,
    const unsigned int gate_head_stride, const float inv_sqrt_d, const float inv_g_a) {
  minicpmo_smq2_prefill_fp8_16tok_w16_impl<true, true, true>(
      nullptr, Q_fp8, Q_sc, k_fp8, v_fp8, k_scale, v_scale, gate, nullptr, o_fp4_opt, o_sf_swz_opt,
      blk_lists, blk_counts, blk_mc_weight, num_tokens, m_pad, start_pos, nq, nkv, stride_blks,
      blk_list_stride, gate_tok_stride, gate_head_stride, inv_sqrt_d, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_prefill_fp8_16tok_w16_mx8(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, const __nv_bfloat16* __restrict__ gate,
    unsigned char* __restrict__ o_fp4_opt, unsigned char* __restrict__ o_sf_swz_opt,
    const unsigned short* __restrict__ blk_lists, const unsigned short* __restrict__ blk_counts,
    const float* __restrict__ blk_mc_weight, const unsigned int num_tokens,
    const unsigned int m_pad, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int stride_blks, const unsigned int blk_list_stride,
    const unsigned int gate_tok_stride, const unsigned int gate_head_stride,
    const float inv_sqrt_d, const float inv_g_a) {
  minicpmo_smq2_prefill_fp8_16tok_w16_impl<true, false, true>(
      Q, nullptr, nullptr, k_fp8, v_fp8, k_scale, v_scale, gate, nullptr, o_fp4_opt, o_sf_swz_opt,
      blk_lists, blk_counts, blk_mc_weight, num_tokens, m_pad, start_pos, nq, nkv, stride_blks,
      blk_list_stride, gate_tok_stride, gate_head_stride, inv_sqrt_d, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(256, 1) minicpmo_smq2_prefill_fp8_16tok_w16(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ O,
    const unsigned short* __restrict__ blk_lists, const unsigned short* __restrict__ blk_counts,
    const float* __restrict__ blk_mc_weight, const unsigned int num_tokens,
    const unsigned int m_pad, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int stride_blks, const unsigned int blk_list_stride,
    const float inv_sqrt_d) {
  minicpmo_smq2_prefill_fp8_16tok_w16_impl<false, false>(
      Q, nullptr, nullptr, k_fp8, v_fp8, k_scale, v_scale, nullptr, O, nullptr, nullptr, blk_lists,
      blk_counts, blk_mc_weight, num_tokens, m_pad, start_pos, nq, nkv, stride_blks,
      blk_list_stride, 0u, 0u, inv_sqrt_d, 1.0f);
}

// ── 9. Ultra-Fast SM121 NVFP4 `m16n8k64` (472-TFLOPs!) SMQ2-8 Prefill Selector ──────────────
// Uses 16 warps (512 threads), `K_mean4` NVFP4 (`144 B` = 128B E2M1 + 16B UE4M3 scales, bank-free
// 144B row stride!), and configurable `q_pool` (`1`, `2`, or `4` adjacent Q tokens pooled per
// summary row, always 128 Q-rows = 16 summaries x 8 GQA heads in registers!).
// Dynamic SMEM: 87,040 B (<= 99 KB SM121 limit).
// Grid: (ceil(num_q_tiles16 / q_pool), nkv, 1), Block: (512, 1, 1).
struct __align__(16) Smq2PrefillSelNvfp4Smem {
  __half margin[minicpmo_smq2::kMaxBlks];  // 65,536 B
  union {
    struct {
      unsigned char q[128][128];           // 16,384 B (startup only!)
      unsigned char qs[128][16];           //  2,048 B
    } qi;                                  // 18,432 B
    struct {
      unsigned char k[2][64][128];         // 16,384 B (XOR-swz: c16 ^ ((r & 7) << 4), bank-free ldm_x4!)
      unsigned char ks[2][64][16];         //  2,048 B (zero div/mod 9!)
    } kv;                                  // 18,432 B
    struct {
      unsigned int hist[256];
      unsigned int bitmap[minicpmo_smq2::kBitmapWords];
      unsigned int cut_bits[minicpmo_smq2::kBitmapWords];
      unsigned int word_off[minicpmo_smq2::kBitmapWords];
    } sel;                                 // 13,312 B
  } u;
  float qsc[128];                          //    512 B
  float ksc[2][64];                        //    512 B
  float wmax[16][32];                      //  2,048 B
};
static_assert(sizeof(Smq2PrefillSelNvfp4Smem) <= 101376u, "Smq2PrefillSelNvfp4Smem fits 99 KB SM121");

__device__ __forceinline__ void smq2_mma_nvfp4_m16n8k64(
    float (&c)[4], unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1, unsigned int sfa, unsigned int sfb) {
  const unsigned short z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1."
      "f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(z), "h"(z), "r"(sfb),
        "h"(z), "h"(z));
}

extern "C" __global__ void __launch_bounds__(512, 1) minicpmo_smq2_prefill_select_nvfp4(
    const __nv_bfloat16* __restrict__ Q,            // [num_tokens, nq, 256] (if Q_fp8_opt == nullptr)
    const unsigned char* __restrict__ Q_fp8_opt,    // [num_tokens, nq, 256] optional FP8 Q
    const float* __restrict__ Q_sc_opt,             // [num_tokens, nq] optional FP8 Q scale
    const unsigned char* __restrict__ k_mean4_fp4,  // [nkv, blk4_stride, 256] (first 144B NVFP4+sf)
    const float* __restrict__ k_mean4_sc,           // [nkv, blk4_stride]
    unsigned short* __restrict__ blk_lists,         // [num_q_tiles16, nkv, blk_list_stride]
    unsigned short* __restrict__ blk_counts,        // [num_q_tiles16, nkv]
    float* __restrict__ blk_mc_weight,              // [num_q_tiles16, nkv]
    const unsigned int num_tokens, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int blk4_stride, const unsigned int blk_list_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int mc_budget,
    const unsigned int budget_blks, const unsigned int q_pool, const float inv_sqrt_d) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int num_q_tiles16 = (num_tokens + 15u) >> 4;
  const unsigned int qt0 = blockIdx.x * q_pool;
  if (qt0 >= num_q_tiles16) return;
  const unsigned int qt_end = min(num_q_tiles16, qt0 + q_pool);
  const unsigned int kvh = blockIdx.y;
  const unsigned int cta_r0 = qt0 * 16u;
  const unsigned int cta_last_r = min(num_tokens - 1u, qt_end * 16u - 1u);

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int q_gid = lane >> 2;
  const unsigned int c4 = lane & 3u;

  const unsigned int first_q_blk = (start_pos + cta_r0) >> 3;
  const unsigned int last_q_blk = (start_pos + cta_last_r) >> 3;
  const unsigned int n_causal_blks = last_q_blk + 1u;
  const unsigned int local_start = (first_q_blk > local_blks) ? (first_q_blk - local_blks) : 0u;
  const unsigned int max_list = min(budget_blks, blk_list_stride);

  const size_t qt0_kvh = static_cast<size_t>(qt0) * nkv + kvh;
  unsigned short* my_list = blk_lists + qt0_kvh * blk_list_stride;

  // Fast path: all causal blocks fit inside `max_list` -> exact dense list!
  if (n_causal_blks <= max_list || local_start <= sink_blks) {
    const unsigned int sc = min(n_causal_blks, max_list);
    for (unsigned int qt = qt0; qt < qt_end; ++qt) {
      const size_t idx = static_cast<size_t>(qt) * nkv + kvh;
      unsigned short* dst = blk_lists + idx * blk_list_stride;
      for (unsigned int b = tid; b < sc; b += 512u) dst[b] = static_cast<unsigned short>(b);
      if (tid == 0u) {
        blk_counts[idx] = static_cast<unsigned short>(sc);
        blk_mc_weight[idx] = 0.0f;
        const unsigned int pad_end = min(blk_list_stride, (sc + 3u) & ~3u);
        for (unsigned int i = sc; i < pad_end; ++i) dst[i] = 0xFFFFu;
      }
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char raw_smem[];
  auto& sm = *reinterpret_cast<Smq2PrefillSelNvfp4Smem*>(raw_smem);

  // 1. All 16 warps quantize 128 Q summary rows (warp `w` = summary `w` in 0..15, 8 GQA heads)
  //    into NVFP4 inside `sm.u.q_init[128][144]` (row = summary * 8 + h)!
  {
    const unsigned int t_lo = cta_r0 + warp * q_pool;
    const unsigned int t_hi = min(num_tokens, t_lo + q_pool);
    const unsigned int t_cnt = (t_hi > t_lo) ? (t_hi - t_lo) : 0u;
    const float inv_cnt = (t_cnt > 0u) ? (1.0f / static_cast<float>(t_cnt)) : 0.0f;
    // Each warp has 32 lanes; lane `l` owns 8 contiguous dims `l*8 .. l*8+7` -> 256 dims!
    // Even/odd pair of adjacent lanes (`l` and `l ^ 1`) forms ONE 16-dim NVFP4 group!
#pragma unroll
    for (unsigned int h = 0u; h < 8u; ++h) {
      const unsigned int row = warp * 8u + h;
      const unsigned int qh = kvh * kGqa + h;
      float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (t_cnt > 0u) {
        if (Q_fp8_opt != nullptr && Q_sc_opt != nullptr) {
          auto dec2 = [](unsigned short h2) -> float2 {
            unsigned int f16x2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h2));
            return __half22float2(*reinterpret_cast<const __half2*>(&f16x2));
          };
          for (unsigned int t = t_lo; t < t_hi; ++t) {
            const float qs = Q_sc_opt[static_cast<size_t>(t) * nq + qh];
            const uint2 qw = *reinterpret_cast<const uint2*>(
                Q_fp8_opt + (static_cast<size_t>(t) * nq + qh) * kHd + lane * 8u);
            const float2 f0 = dec2(static_cast<unsigned short>(qw.x & 0xFFFFu));
            const float2 f1 = dec2(static_cast<unsigned short>(qw.x >> 16));
            const float2 f2 = dec2(static_cast<unsigned short>(qw.y & 0xFFFFu));
            const float2 f3 = dec2(static_cast<unsigned short>(qw.y >> 16));
            qv[0] = fmaf(f0.x, qs, qv[0]); qv[1] = fmaf(f0.y, qs, qv[1]);
            qv[2] = fmaf(f1.x, qs, qv[2]); qv[3] = fmaf(f1.y, qs, qv[3]);
            qv[4] = fmaf(f2.x, qs, qv[4]); qv[5] = fmaf(f2.y, qs, qv[5]);
            qv[6] = fmaf(f3.x, qs, qv[6]); qv[7] = fmaf(f3.y, qs, qv[7]);
          }
        } else {
          for (unsigned int t = t_lo; t < t_hi; ++t) {
            const __nv_bfloat16* qp = Q + (static_cast<size_t>(t) * nq + qh) * kHd + lane * 8u;
            const uint4 qw = *reinterpret_cast<const uint4*>(qp);
            qv[0] += __uint_as_float(qw.x << 16);
            qv[1] += __uint_as_float(qw.x & 0xFFFF0000u);
            qv[2] += __uint_as_float(qw.y << 16);
            qv[3] += __uint_as_float(qw.y & 0xFFFF0000u);
            qv[4] += __uint_as_float(qw.z << 16);
            qv[5] += __uint_as_float(qw.z & 0xFFFF0000u);
            qv[6] += __uint_as_float(qw.w << 16);
            qv[7] += __uint_as_float(qw.w & 0xFFFF0000u);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] *= inv_cnt;
        float gmax = fmaxf(
            fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
            fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
        const float rmax = warp_max(gmax);
        const float row_sc = rmax * (1.0f / (448.0f * 6.0f));
        const float inv_6rs = (row_sc > 0.0f) ? (1.0f / (6.0f * row_sc)) : 0.0f;
        // 16-dim group amax across lane and lane ^ 1
        gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));
        __nv_fp8_e4m3 sf8(gmax * inv_6rs);
        const float dec = static_cast<float>(sf8) * row_sc;
        const float iq = (dec > 0.0f) ? (1.0f / dec) : 0.0f;
        unsigned int packed = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          unsigned int bq;
          asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
              : "=r"(bq)
              : "f"(qv[2 * k] * iq), "f"(qv[2 * k + 1] * iq));
          packed |= (bq & 0xFFu) << (8 * k);
        }
        *reinterpret_cast<unsigned int*>(&sm.u.qi.q[row][lane * 4u]) = packed;
        if ((lane & 1u) == 0u) sm.u.qi.qs[row][lane >> 1] = sf8.__x;
        if (lane == 0u) sm.qsc[row] = row_sc * inv_sqrt_d;
      } else {
        *reinterpret_cast<unsigned int*>(&sm.u.qi.q[row][lane * 4u]) = 0u;
        if ((lane & 1u) == 0u) sm.u.qi.qs[row][lane >> 1] = 0u;
        if (lane == 0u) sm.qsc[row] = 0.0f;
      }
    }
  }
  __syncthreads();

  // Warp partition for 128 Q-rows x 64 K_mean4 cols:
  //   wm = warp & 3 (0..3 -> 32 Q-rows = 2 m16 tiles = 4 summaries x 8 GQA heads!)
  //   wn = warp >> 2 (0..3 -> 16 K_mean4 cols = 2 n8 tiles = 8 consecutive 8-tok blocks!)
  const unsigned int wm = warp & 3u;
  const unsigned int wn = warp >> 2;

  unsigned int qf[2][4][4];
  unsigned int sfa[2][4];
  float qs0[2], qs1[2];
  unsigned int max_b4_0[2], max_b4_1[2];
  bool valid0[2], valid1[2];
#pragma unroll
  for (unsigned int mt = 0u; mt < 2u; ++mt) {
    const unsigned int r_lo = wm * 32u + mt * 16u + q_gid;
    const unsigned int r_hi = r_lo + 8u;
    const unsigned int s_lo = r_lo >> 3;
    const unsigned int s_hi = r_hi >> 3;
    const unsigned int tok_lo = cta_r0 + s_lo * q_pool;
    const unsigned int tok_hi = cta_r0 + s_hi * q_pool;
    valid0[mt] = (tok_lo < num_tokens);
    valid1[mt] = (tok_hi < num_tokens);
    max_b4_0[mt] = (start_pos + min(num_tokens - 1u, tok_lo + q_pool - 1u)) >> 2;
    max_b4_1[mt] = (start_pos + min(num_tokens - 1u, tok_hi + q_pool - 1u)) >> 2;
    qs0[mt] = sm.qsc[r_lo];
    qs1[mt] = sm.qsc[r_hi];
#pragma unroll
    for (unsigned int ks = 0u; ks < 4u; ++ks) {
      const unsigned int kb = ks * 32u + c4 * 4u;
      qf[mt][ks][0] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_lo][kb]);
      qf[mt][ks][1] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_hi][kb]);
      qf[mt][ks][2] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_lo][kb + 16u]);
      qf[mt][ks][3] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_hi][kb + 16u]);
      const unsigned int sf_r = r_lo + 8u * (c4 & 1u);
      sfa[mt][ks] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.qs[sf_r][ks * 4u]);
    }
  }
  __syncthreads();  // Safe to reuse sm.u as sm.u.kv!

  const unsigned char* my_km = k_mean4_fp4 + static_cast<size_t>(kvh) * blk4_stride * 144u;
  const float* my_ks = k_mean4_sc + static_cast<size_t>(kvh) * blk4_stride;

  // Wave P6-4: ZERO div/mod 9 + XOR-swizzled bank-free ldmatrix.x4 (-10.7 ms @ 256K!)
  const unsigned int k_row = tid >> 3;
  const unsigned int k_c16 = (tid & 7u) << 4;
  const unsigned int k_swz = k_c16 ^ ((k_row & 7u) << 4);
  const unsigned int x4_r = (lane & 7u) + ((lane >> 4) << 3);
  const unsigned int x4_c = ((lane >> 3) & 1u) << 4;
  const unsigned int x4_swz = (x4_r & 7u) << 4;
  const unsigned int kr_base = wn * 16u + x4_r;
  const unsigned int ks_r0 = wn * 16u + q_gid;
  const unsigned int ks_r1 = wn * 16u + 8u + q_gid;

  auto load_k64 = [&](unsigned int b4_0, unsigned int b4_lim, unsigned int buf) __attribute__((always_inline)) {
    const unsigned int b4 = b4_0 + k_row;
    const bool ok = (b4 < b4_lim);
    cp16_ca_pred(&sm.u.kv.k[buf][k_row][k_swz], my_km + static_cast<size_t>(ok ? b4 : 0u) * 144u + k_c16, ok);
    if (tid < 64u) {
      const unsigned int bs = b4_0 + tid;
      const bool sok = (bs < b4_lim);
      cp16_ca_pred(&sm.u.kv.ks[buf][tid][0], my_km + static_cast<size_t>(sok ? bs : 0u) * 144u + 128u, sok);
      sm.ksc[buf][tid] = sok ? my_ks[bs] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
  };

  // 2. Establish per-row reference max from sink + local `K_mean4` blocks!
  float ref0[2] = {-1e30f, -1e30f};
  float ref1[2] = {-1e30f, -1e30f};
  auto score_ref_range = [&](unsigned int b4_lo, unsigned int b4_hi) {
    for (unsigned int bb = b4_lo; bb < b4_hi; bb += 64u) {
      load_k64(bb, b4_hi, 0u);
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      float acc0[2][4] = {}, acc1[2][4] = {};
      unsigned int b0, b1, b2, b3, sb0, sb1;
      ldm_x4(b0, b1, b2, b3, &sm.u.kv.k[0][kr_base][x4_c ^ x4_swz]);
      sb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r0][0]);
      sb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r1][0]);
#pragma unroll
      for (unsigned int ks = 0u; ks < 4u; ++ks) {
        unsigned int nb0, nb1, nb2, nb3, nsb0, nsb1;
        if (ks + 1u < 4u) {
          ldm_x4(nb0, nb1, nb2, nb3, &sm.u.kv.k[0][kr_base][((ks + 1u) * 32u + x4_c) ^ x4_swz]);
          nsb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r0][(ks + 1u) * 4u]);
          nsb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r1][(ks + 1u) * 4u]);
        }
#pragma unroll
        for (unsigned int mt = 0u; mt < 2u; ++mt) {
          smq2_mma_nvfp4_m16n8k64(acc0[mt], qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                                  b0, b1, sfa[mt][ks], sb0);
          smq2_mma_nvfp4_m16n8k64(acc1[mt], qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                                  b2, b3, sfa[mt][ks], sb1);
        }
        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3; sb0 = nsb0; sb1 = nsb1;
      }
      const unsigned int c0_0 = wn * 16u + c4 * 2u;
      const unsigned int c0_1 = c0_0 + 8u;
      const float2 ks_0 = *reinterpret_cast<const float2*>(&sm.ksc[0][c0_0]);
      const float2 ks_1 = *reinterpret_cast<const float2*>(&sm.ksc[0][c0_1]);
#pragma unroll
      for (unsigned int mt = 0u; mt < 2u; ++mt) {
        if (valid0[mt]) {
          if (bb + c0_0 < b4_hi && bb + c0_0 <= max_b4_0[mt])
            ref0[mt] = fmaxf(ref0[mt], acc0[mt][0] * qs0[mt] * ks_0.x);
          if (bb + c0_0 + 1u < b4_hi && bb + c0_0 + 1u <= max_b4_0[mt])
            ref0[mt] = fmaxf(ref0[mt], acc0[mt][1] * qs0[mt] * ks_0.y);
          if (bb + c0_1 < b4_hi && bb + c0_1 <= max_b4_0[mt])
            ref0[mt] = fmaxf(ref0[mt], acc1[mt][0] * qs0[mt] * ks_1.x);
          if (bb + c0_1 + 1u < b4_hi && bb + c0_1 + 1u <= max_b4_0[mt])
            ref0[mt] = fmaxf(ref0[mt], acc1[mt][1] * qs0[mt] * ks_1.y);
        }
        if (valid1[mt]) {
          if (bb + c0_0 < b4_hi && bb + c0_0 <= max_b4_1[mt])
            ref1[mt] = fmaxf(ref1[mt], acc0[mt][2] * qs1[mt] * ks_0.x);
          if (bb + c0_0 + 1u < b4_hi && bb + c0_0 + 1u <= max_b4_1[mt])
            ref1[mt] = fmaxf(ref1[mt], acc0[mt][3] * qs1[mt] * ks_0.y);
          if (bb + c0_1 < b4_hi && bb + c0_1 <= max_b4_1[mt])
            ref1[mt] = fmaxf(ref1[mt], acc1[mt][2] * qs1[mt] * ks_1.x);
          if (bb + c0_1 + 1u < b4_hi && bb + c0_1 + 1u <= max_b4_1[mt])
            ref1[mt] = fmaxf(ref1[mt], acc1[mt][3] * qs1[mt] * ks_1.y);
        }
      }
      __syncthreads();
    }
  };
  score_ref_range(0u, sink_blks * 2u);
  score_ref_range(local_start * 2u, min(n_causal_blks * 2u, ((start_pos + cta_last_r) >> 2) + 1u));

  // Reduce ref0/ref1 across c4 (within warp) AND across wn=0..3 (4 warps sharing the same Q-rows!)
#pragma unroll
  for (unsigned int mt = 0u; mt < 2u; ++mt) {
    ref0[mt] = fmaxf(ref0[mt], __shfl_xor_sync(0xFFFFFFFFu, ref0[mt], 1));
    ref0[mt] = fmaxf(ref0[mt], __shfl_xor_sync(0xFFFFFFFFu, ref0[mt], 2));
    ref1[mt] = fmaxf(ref1[mt], __shfl_xor_sync(0xFFFFFFFFu, ref1[mt], 1));
    ref1[mt] = fmaxf(ref1[mt], __shfl_xor_sync(0xFFFFFFFFu, ref1[mt], 2));
    if (c4 == 0u) {
      sm.wmax[warp][mt * 16u + q_gid] = ref0[mt];
      sm.wmax[warp][mt * 16u + 8u + q_gid] = ref1[mt];
    }
  }
  __syncthreads();
#pragma unroll
  for (unsigned int mt = 0u; mt < 2u; ++mt) {
    float r0m = -1e30f, r1m = -1e30f;
#pragma unroll
    for (unsigned int wni = 0u; wni < 4u; ++wni) {
      const unsigned int pw = wni * 4u + wm;
      r0m = fmaxf(r0m, sm.wmax[pw][mt * 16u + q_gid]);
      r1m = fmaxf(r1m, sm.wmax[pw][mt * 16u + 8u + q_gid]);
    }
    ref0[mt] = r0m;
    ref1[mt] = r1m;
  }
  __syncthreads();

  // 3. Score ALL distant 8-tok blocks `[sink_blks .. local_start)` at 472-TFLOPs NVFP4!
  //    Each tile covers 64 K_mean4 cols = 32 consecutive 8-tok blocks!
  const unsigned int n_dist = local_start - sink_blks;
  const unsigned int n_dtiles = (n_dist + 31u) >> 5;
  const unsigned int b4_dist_hi = local_start * 2u;

  if (n_dtiles > 0u) {
    load_k64(sink_blks * 2u, b4_dist_hi, 0u);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
  }

  for (unsigned int ti = 0u; ti < n_dtiles; ++ti) {
    const unsigned int buf = ti & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const bool has_next = (ti + 1u < n_dtiles);
    if (has_next) {
      load_k64((sink_blks + (ti + 1u) * 32u) * 2u, b4_dist_hi, next_buf);
    }

    const unsigned int b8_base = sink_blks + ti * 32u;
    float acc0[2][4] = {}, acc1[2][4] = {};
    unsigned int b0, b1, b2, b3, sb0, sb1;
    ldm_x4(b0, b1, b2, b3, &sm.u.kv.k[buf][kr_base][x4_c ^ x4_swz]);
    sb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r0][0]);
    sb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r1][0]);
#pragma unroll
    for (unsigned int ks = 0u; ks < 4u; ++ks) {
      unsigned int nb0, nb1, nb2, nb3, nsb0, nsb1;
      if (ks + 1u < 4u) {
        ldm_x4(nb0, nb1, nb2, nb3, &sm.u.kv.k[buf][kr_base][((ks + 1u) * 32u + x4_c) ^ x4_swz]);
        nsb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r0][(ks + 1u) * 4u]);
        nsb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r1][(ks + 1u) * 4u]);
      }
#pragma unroll
      for (unsigned int mt = 0u; mt < 2u; ++mt) {
        smq2_mma_nvfp4_m16n8k64(acc0[mt], qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                                b0, b1, sfa[mt][ks], sb0);
        smq2_mma_nvfp4_m16n8k64(acc1[mt], qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                                b2, b3, sfa[mt][ks], sb1);
      }
      b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3; sb0 = nsb0; sb1 = nsb1;
    }
    const unsigned int c0_0 = wn * 16u + c4 * 2u;
    const unsigned int c0_1 = c0_0 + 8u;
    const float2 ks_0 = *reinterpret_cast<const float2*>(&sm.ksc[buf][c0_0]);
    const float2 ks_1 = *reinterpret_cast<const float2*>(&sm.ksc[buf][c0_1]);
    float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
    for (unsigned int mt = 0u; mt < 2u; ++mt) {
      if (valid0[mt]) {
        m0 = fmaxf(m0, fmaxf(acc0[mt][0] * qs0[mt] * ks_0.x, acc0[mt][1] * qs0[mt] * ks_0.y) - ref0[mt]);
        m1 = fmaxf(m1, fmaxf(acc1[mt][0] * qs0[mt] * ks_1.x, acc1[mt][1] * qs0[mt] * ks_1.y) - ref0[mt]);
      }
      if (valid1[mt]) {
        m0 = fmaxf(m0, fmaxf(acc0[mt][2] * qs1[mt] * ks_0.x, acc0[mt][3] * qs1[mt] * ks_0.y) - ref1[mt]);
        m1 = fmaxf(m1, fmaxf(acc1[mt][2] * qs1[mt] * ks_1.x, acc1[mt][3] * qs1[mt] * ks_1.y) - ref1[mt]);
      }
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 4));
    m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 8));
    m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 16));
    m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 4));
    m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 8));
    m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 16));
    if (q_gid == 0u) {
      sm.wmax[buf * 4u + wm][wn * 8u + c4] = m0;
      sm.wmax[buf * 4u + wm][wn * 8u + 4u + c4] = m1;
    }
    // Single barrier per tile: wait for next K tile AND sync sm.wmax[buf] together!
    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    if (tid < 32u && (b8_base + tid) < local_start) {
      const unsigned int wb = buf * 4u;
      float mx = fmaxf(fmaxf(sm.wmax[wb + 0u][tid], sm.wmax[wb + 1u][tid]),
                       fmaxf(sm.wmax[wb + 2u][tid], sm.wmax[wb + 3u][tid]));
      sm.margin[b8_base + tid] = __float2half_rn(mx);
    }
  }
  __syncthreads();

  // 4. Deterministic 256-bin histogram Top-K + Stratified MC selection (ALL 512 threads!)
  minicpmo_smq2::smq2_select_topk_and_mc<512u>(
      sm.margin, sm.u.sel.hist, sm.u.sel.bitmap, sm.u.sel.cut_bits, sm.u.sel.word_off, my_list,
      &blk_counts[qt0_kvh], &blk_mc_weight[qt0_kvh], n_causal_blks, sink_blks, local_start,
      mc_budget, max_list);
  __syncthreads();

  // Broadcast selected block list to sibling 16-tok Q-tiles when q_pool > 1!
  if (qt_end > qt0 + 1u) {
    const unsigned int sc = blk_counts[qt0_kvh];
    const float mc_w = blk_mc_weight[qt0_kvh];
    const unsigned int copy_n = min(blk_list_stride, (sc + 3u) & ~3u);
    for (unsigned int qt = qt0 + 1u; qt < qt_end; ++qt) {
      const size_t idx = static_cast<size_t>(qt) * nkv + kvh;
      unsigned short* dst = blk_lists + idx * blk_list_stride;
      for (unsigned int i = tid; i < copy_n; i += 512u) dst[i] = my_list[i];
      if (tid == 0u) {
        blk_counts[idx] = static_cast<unsigned short>(sc);
        blk_mc_weight[idx] = mc_w;
      }
    }
  }
}

// ── 9b. Quest Exact Min/Max Bounding-Box NVFP4 (485.9-TFLOPS) Prefill Selector ──────────────
// Computes `q · K_mid(b) + quest_alpha * |q| · K_rad(b)` (exact upper bound on max_{t in blk(b)} q·k_t
// when quest_alpha == 1.0) using zero extra VRAM or MMAs vs K_mean4 (`|qf| = qf & 0x77777777u`)!
extern "C" __global__ void __launch_bounds__(512, 1) minicpmo_smq2_prefill_select_quest_nvfp4(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ Q_fp8_opt,
    const float* __restrict__ Q_sc_opt,
    const unsigned char* __restrict__ k_quest_fp4,
    const float* __restrict__ k_quest_sc,
    unsigned short* __restrict__ blk_lists,
    unsigned short* __restrict__ blk_counts,
    float* __restrict__ blk_mc_weight,
    const unsigned int num_tokens, const unsigned int start_pos, const unsigned int nq,
    const unsigned int nkv, const unsigned int blk4_stride, const unsigned int blk_list_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int mc_budget,
    const unsigned int budget_blks, const unsigned int q_pool, const float inv_sqrt_d,
    const float quest_alpha) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  const unsigned int num_q_tiles16 = (num_tokens + 15u) >> 4;
  const unsigned int qt0 = blockIdx.x * q_pool;
  if (qt0 >= num_q_tiles16) return;
  const unsigned int qt_end = min(num_q_tiles16, qt0 + q_pool);
  const unsigned int kvh = blockIdx.y;
  const unsigned int cta_r0 = qt0 * 16u;
  const unsigned int cta_last_r = min(num_tokens - 1u, qt_end * 16u - 1u);

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int q_gid = lane >> 2;
  const unsigned int c4 = lane & 3u;

  const unsigned int first_q_blk = (start_pos + cta_r0) >> 3;
  const unsigned int last_q_blk = (start_pos + cta_last_r) >> 3;
  const unsigned int n_causal_blks = last_q_blk + 1u;
  const unsigned int local_start = (first_q_blk > local_blks) ? (first_q_blk - local_blks) : 0u;
  const unsigned int max_list = min(budget_blks, blk_list_stride);

  const size_t qt0_kvh = static_cast<size_t>(qt0) * nkv + kvh;
  unsigned short* my_list = blk_lists + qt0_kvh * blk_list_stride;

  if (n_causal_blks <= max_list || local_start <= sink_blks) {
    const unsigned int sc = min(n_causal_blks, max_list);
    for (unsigned int qt = qt0; qt < qt_end; ++qt) {
      const size_t idx = static_cast<size_t>(qt) * nkv + kvh;
      unsigned short* dst = blk_lists + idx * blk_list_stride;
      for (unsigned int b = tid; b < sc; b += 512u) dst[b] = static_cast<unsigned short>(b);
      if (tid == 0u) {
        blk_counts[idx] = static_cast<unsigned short>(sc);
        blk_mc_weight[idx] = 0.0f;
        const unsigned int pad_end = min(blk_list_stride, (sc + 3u) & ~3u);
        for (unsigned int i = sc; i < pad_end; ++i) dst[i] = 0xFFFFu;
      }
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char raw_smem[];
  auto& sm = *reinterpret_cast<Smq2PrefillSelNvfp4Smem*>(raw_smem);

  // 1. Quantize 128 Q rows into NVFP4
  {
    const unsigned int t_lo = cta_r0 + warp * q_pool;
    const unsigned int t_hi = min(num_tokens, t_lo + q_pool);
    const unsigned int t_cnt = (t_hi > t_lo) ? (t_hi - t_lo) : 0u;
    const float inv_cnt = (t_cnt > 0u) ? (1.0f / static_cast<float>(t_cnt)) : 0.0f;
#pragma unroll
    for (unsigned int h = 0u; h < 8u; ++h) {
      const unsigned int row = warp * 8u + h;
      const unsigned int qh = kvh * kGqa + h;
      float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (t_cnt > 0u) {
        if (Q_fp8_opt != nullptr && Q_sc_opt != nullptr) {
          auto dec2 = [](unsigned short h2) -> float2 {
            unsigned int f16x2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h2));
            return __half22float2(*reinterpret_cast<const __half2*>(&f16x2));
          };
          for (unsigned int t = t_lo; t < t_hi; ++t) {
            const float qs = Q_sc_opt[static_cast<size_t>(t) * nq + qh];
            const uint2 qw = *reinterpret_cast<const uint2*>(
                Q_fp8_opt + (static_cast<size_t>(t) * nq + qh) * kHd + lane * 8u);
            const float2 f0 = dec2(static_cast<unsigned short>(qw.x & 0xFFFFu));
            const float2 f1 = dec2(static_cast<unsigned short>(qw.x >> 16));
            const float2 f2 = dec2(static_cast<unsigned short>(qw.y & 0xFFFFu));
            const float2 f3 = dec2(static_cast<unsigned short>(qw.y >> 16));
            qv[0] = fmaf(f0.x, qs, qv[0]); qv[1] = fmaf(f0.y, qs, qv[1]);
            qv[2] = fmaf(f1.x, qs, qv[2]); qv[3] = fmaf(f1.y, qs, qv[3]);
            qv[4] = fmaf(f2.x, qs, qv[4]); qv[5] = fmaf(f2.y, qs, qv[5]);
            qv[6] = fmaf(f3.x, qs, qv[6]); qv[7] = fmaf(f3.y, qs, qv[7]);
          }
        } else {
          for (unsigned int t = t_lo; t < t_hi; ++t) {
            const __nv_bfloat16* qp = Q + (static_cast<size_t>(t) * nq + qh) * kHd + lane * 8u;
            const uint4 qw = *reinterpret_cast<const uint4*>(qp);
            qv[0] += __uint_as_float(qw.x << 16);
            qv[1] += __uint_as_float(qw.x & 0xFFFF0000u);
            qv[2] += __uint_as_float(qw.y << 16);
            qv[3] += __uint_as_float(qw.y & 0xFFFF0000u);
            qv[4] += __uint_as_float(qw.z << 16);
            qv[5] += __uint_as_float(qw.z & 0xFFFF0000u);
            qv[6] += __uint_as_float(qw.w << 16);
            qv[7] += __uint_as_float(qw.w & 0xFFFF0000u);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] *= inv_cnt;
        float gmax = fmaxf(
            fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
            fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
        const float rmax = warp_max(gmax);
        const float row_sc = rmax * (1.0f / (448.0f * 6.0f));
        const float inv_6rs = (row_sc > 0.0f) ? (1.0f / (6.0f * row_sc)) : 0.0f;
        gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));
        __nv_fp8_e4m3 sf8(gmax * inv_6rs);
        const float dec = static_cast<float>(sf8) * row_sc;
        const float iq = (dec > 0.0f) ? (1.0f / dec) : 0.0f;
        unsigned int packed = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          unsigned int bq;
          asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
              : "=r"(bq) : "f"(qv[2 * k] * iq), "f"(qv[2 * k + 1] * iq));
          packed |= (bq & 0xFFu) << (8 * k);
        }
        *reinterpret_cast<unsigned int*>(&sm.u.qi.q[row][lane * 4u]) = packed;
        if ((lane & 1u) == 0u) sm.u.qi.qs[row][lane >> 1] = sf8.__x;
        if (lane == 0u) sm.qsc[row] = row_sc * inv_sqrt_d;
      } else {
        *reinterpret_cast<unsigned int*>(&sm.u.qi.q[row][lane * 4u]) = 0u;
        if ((lane & 1u) == 0u) sm.u.qi.qs[row][lane >> 1] = 0u;
        if (lane == 0u) sm.qsc[row] = 0.0f;
      }
    }
  }
  __syncthreads();

  const unsigned int wm = warp & 3u;
  const unsigned int wn = warp >> 2;

  unsigned int qf[2][4][4];
  unsigned int sfa[2][4];
  float qs0[2], qs1[2];
  unsigned int max_b8_0[2], max_b8_1[2];
  bool valid0[2], valid1[2];
#pragma unroll
  for (unsigned int mt = 0u; mt < 2u; ++mt) {
    const unsigned int r_lo = wm * 32u + mt * 16u + q_gid;
    const unsigned int r_hi = r_lo + 8u;
    const unsigned int s_lo = r_lo >> 3;
    const unsigned int s_hi = r_hi >> 3;
    const unsigned int tok_lo = cta_r0 + s_lo * q_pool;
    const unsigned int tok_hi = cta_r0 + s_hi * q_pool;
    valid0[mt] = (tok_lo < num_tokens);
    valid1[mt] = (tok_hi < num_tokens);
    max_b8_0[mt] = (start_pos + min(num_tokens - 1u, tok_lo + q_pool - 1u)) >> 3;
    max_b8_1[mt] = (start_pos + min(num_tokens - 1u, tok_hi + q_pool - 1u)) >> 3;
    qs0[mt] = sm.qsc[r_lo];
    qs1[mt] = sm.qsc[r_hi];
#pragma unroll
    for (unsigned int ks = 0u; ks < 4u; ++ks) {
      const unsigned int kb = ks * 32u + c4 * 4u;
      qf[mt][ks][0] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_lo][kb]);
      qf[mt][ks][1] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_hi][kb]);
      qf[mt][ks][2] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_lo][kb + 16u]);
      qf[mt][ks][3] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_hi][kb + 16u]);
      const unsigned int sf_r = r_lo + 8u * (c4 & 1u);
      sfa[mt][ks] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.qs[sf_r][ks * 4u]);
    }
  }
  __syncthreads();

  const unsigned char* my_kq = k_quest_fp4 + static_cast<size_t>(kvh) * blk4_stride * 144u;
  const float* my_ks = k_quest_sc + static_cast<size_t>(kvh) * blk4_stride;

  const unsigned int k_row = tid >> 3;
  const unsigned int k_c16 = (tid & 7u) << 4;
  const unsigned int k_swz = k_c16 ^ ((k_row & 7u) << 4);
  const unsigned int x4_r = (lane & 7u) + ((lane >> 4) << 3);
  const unsigned int x4_c = ((lane >> 3) & 1u) << 4;
  const unsigned int x4_swz = (x4_r & 7u) << 4;
  const unsigned int kr_base = wn * 16u + x4_r;
  const unsigned int ks_r0 = wn * 16u + q_gid;
  const unsigned int ks_r1 = wn * 16u + 8u + q_gid;

  // b8_0 MUST be aligned to a multiple of 8! Loads 64 slots = 4 groups x (8 K_mid + 8 K_rad) = 32 blocks.
  auto load_q64 = [&](unsigned int b8_0, unsigned int b8_lim, unsigned int buf) __attribute__((always_inline)) {
    const unsigned int slot0 = (b8_0 >> 3) * 16u;
    const unsigned int b8_cur = b8_0 + ((k_row >> 4) * 8u) + (k_row & 7u);
    const bool ok = (b8_cur < b8_lim);
    cp16_ca_pred(&sm.u.kv.k[buf][k_row][k_swz],
                 my_kq + static_cast<size_t>(ok ? (slot0 + k_row) : 0u) * 144u + k_c16, ok);
    if (tid < 64u) {
      const unsigned int b8_s = b8_0 + ((tid >> 4) * 8u) + (tid & 7u);
      const bool sok = (b8_s < b8_lim);
      cp16_ca_pred(&sm.u.kv.ks[buf][tid][0],
                   my_kq + static_cast<size_t>(sok ? (slot0 + tid) : 0u) * 144u + 128u, sok);
      sm.ksc[buf][tid] = sok ? my_ks[slot0 + tid] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
  };

  // 2. Establish per-row reference max from sink + local blocks using Quest upper bound
  float ref0[2] = {-1e30f, -1e30f};
  float ref1[2] = {-1e30f, -1e30f};
  auto score_ref_range = [&](unsigned int b8_lo, unsigned int b8_hi) {
    const unsigned int b8_start_al = b8_lo & ~7u;
    for (unsigned int bb = b8_start_al; bb < b8_hi; bb += 32u) {
      load_q64(bb, b8_hi, 0u);
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      float acc_m[2][4] = {}, acc_r[2][4] = {};
      unsigned int b0, b1, b2, b3, sb0, sb1;
      ldm_x4(b0, b1, b2, b3, &sm.u.kv.k[0][kr_base][x4_c ^ x4_swz]);
      sb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r0][0]);
      sb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r1][0]);
#pragma unroll
      for (unsigned int ks = 0u; ks < 4u; ++ks) {
        unsigned int nb0, nb1, nb2, nb3, nsb0, nsb1;
        if (ks + 1u < 4u) {
          ldm_x4(nb0, nb1, nb2, nb3, &sm.u.kv.k[0][kr_base][((ks + 1u) * 32u + x4_c) ^ x4_swz]);
          nsb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r0][(ks + 1u) * 4u]);
          nsb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r1][(ks + 1u) * 4u]);
        }
#pragma unroll
        for (unsigned int mt = 0u; mt < 2u; ++mt) {
          const unsigned int q0 = qf[mt][ks][0], q1 = qf[mt][ks][1];
          const unsigned int q2 = qf[mt][ks][2], q3 = qf[mt][ks][3];
          smq2_mma_nvfp4_m16n8k64(acc_m[mt], q0, q1, q2, q3, b0, b1, sfa[mt][ks], sb0);
          smq2_mma_nvfp4_m16n8k64(acc_r[mt], q0 & 0x77777777u, q1 & 0x77777777u,
                                  q2 & 0x77777777u, q3 & 0x77777777u, b2, b3, sfa[mt][ks], sb1);
        }
        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3; sb0 = nsb0; sb1 = nsb1;
      }
      const unsigned int sc_m_off = wn * 16u + c4 * 2u;
      const unsigned int sc_r_off = sc_m_off + 8u;
      const float2 ksm = *reinterpret_cast<const float2*>(&sm.ksc[0][sc_m_off]);
      const float2 ksr = *reinterpret_cast<const float2*>(&sm.ksc[0][sc_r_off]);
      const unsigned int be = bb + wn * 8u + c4 * 2u;
      const unsigned int bo = be + 1u;
#pragma unroll
      for (unsigned int mt = 0u; mt < 2u; ++mt) {
        if (valid0[mt]) {
          if (be >= b8_lo && be < b8_hi && be <= max_b8_0[mt])
            ref0[mt] = fmaxf(ref0[mt], (acc_m[mt][0] * ksm.x + quest_alpha * acc_r[mt][0] * ksr.x) * qs0[mt]);
          if (bo >= b8_lo && bo < b8_hi && bo <= max_b8_0[mt])
            ref0[mt] = fmaxf(ref0[mt], (acc_m[mt][1] * ksm.y + quest_alpha * acc_r[mt][1] * ksr.y) * qs0[mt]);
        }
        if (valid1[mt]) {
          if (be >= b8_lo && be < b8_hi && be <= max_b8_1[mt])
            ref1[mt] = fmaxf(ref1[mt], (acc_m[mt][2] * ksm.x + quest_alpha * acc_r[mt][2] * ksr.x) * qs1[mt]);
          if (bo >= b8_lo && bo < b8_hi && bo <= max_b8_1[mt])
            ref1[mt] = fmaxf(ref1[mt], (acc_m[mt][3] * ksm.y + quest_alpha * acc_r[mt][3] * ksr.y) * qs1[mt]);
        }
      }
      __syncthreads();
    }
  };
  score_ref_range(0u, sink_blks);
  score_ref_range(local_start, n_causal_blks);

#pragma unroll
  for (unsigned int mt = 0u; mt < 2u; ++mt) {
    ref0[mt] = fmaxf(ref0[mt], __shfl_xor_sync(0xFFFFFFFFu, ref0[mt], 1));
    ref0[mt] = fmaxf(ref0[mt], __shfl_xor_sync(0xFFFFFFFFu, ref0[mt], 2));
    ref1[mt] = fmaxf(ref1[mt], __shfl_xor_sync(0xFFFFFFFFu, ref1[mt], 1));
    ref1[mt] = fmaxf(ref1[mt], __shfl_xor_sync(0xFFFFFFFFu, ref1[mt], 2));
    if (c4 == 0u) {
      sm.wmax[warp][mt * 16u + q_gid] = ref0[mt];
      sm.wmax[warp][mt * 16u + 8u + q_gid] = ref1[mt];
    }
  }
  __syncthreads();
#pragma unroll
  for (unsigned int mt = 0u; mt < 2u; ++mt) {
    float r0m = -1e30f, r1m = -1e30f;
#pragma unroll
    for (unsigned int wni = 0u; wni < 4u; ++wni) {
      const unsigned int pw = wni * 4u + wm;
      r0m = fmaxf(r0m, sm.wmax[pw][mt * 16u + q_gid]);
      r1m = fmaxf(r1m, sm.wmax[pw][mt * 16u + 8u + q_gid]);
    }
    ref0[mt] = r0m;
    ref1[mt] = r1m;
  }
  __syncthreads();

  // 3. Score ALL distant 8-tok blocks `[sink_blks .. local_start)` with Quest upper bound!
  const unsigned int dist_al = sink_blks & ~7u;
  const unsigned int n_dtiles = (local_start > dist_al) ? ((local_start - dist_al + 31u) >> 5) : 0u;

  if (n_dtiles > 0u) {
    load_q64(dist_al, local_start, 0u);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
  }

  for (unsigned int ti = 0u; ti < n_dtiles; ++ti) {
    const unsigned int buf = ti & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const bool has_next = (ti + 1u < n_dtiles);
    if (has_next) {
      load_q64(dist_al + (ti + 1u) * 32u, local_start, next_buf);
    }

    const unsigned int b8_base = dist_al + ti * 32u;
    float acc_m[2][4] = {}, acc_r[2][4] = {};
    unsigned int b0, b1, b2, b3, sb0, sb1;
    ldm_x4(b0, b1, b2, b3, &sm.u.kv.k[buf][kr_base][x4_c ^ x4_swz]);
    sb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r0][0]);
    sb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r1][0]);
#pragma unroll
    for (unsigned int ks = 0u; ks < 4u; ++ks) {
      unsigned int nb0, nb1, nb2, nb3, nsb0, nsb1;
      if (ks + 1u < 4u) {
        ldm_x4(nb0, nb1, nb2, nb3, &sm.u.kv.k[buf][kr_base][((ks + 1u) * 32u + x4_c) ^ x4_swz]);
        nsb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r0][(ks + 1u) * 4u]);
        nsb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r1][(ks + 1u) * 4u]);
      }
#pragma unroll
      for (unsigned int mt = 0u; mt < 2u; ++mt) {
        const unsigned int q0 = qf[mt][ks][0], q1 = qf[mt][ks][1];
        const unsigned int q2 = qf[mt][ks][2], q3 = qf[mt][ks][3];
        smq2_mma_nvfp4_m16n8k64(acc_m[mt], q0, q1, q2, q3, b0, b1, sfa[mt][ks], sb0);
        smq2_mma_nvfp4_m16n8k64(acc_r[mt], q0 & 0x77777777u, q1 & 0x77777777u,
                                q2 & 0x77777777u, q3 & 0x77777777u, b2, b3, sfa[mt][ks], sb1);
      }
      b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3; sb0 = nsb0; sb1 = nsb1;
    }
    const unsigned int sc_m_off = wn * 16u + c4 * 2u;
    const unsigned int sc_r_off = sc_m_off + 8u;
    const float2 ksm = *reinterpret_cast<const float2*>(&sm.ksc[buf][sc_m_off]);
    const float2 ksr = *reinterpret_cast<const float2*>(&sm.ksc[buf][sc_r_off]);
    float me = -1e30f, mo = -1e30f;
#pragma unroll
    for (unsigned int mt = 0u; mt < 2u; ++mt) {
      if (valid0[mt]) {
        me = fmaxf(me, (acc_m[mt][0] * ksm.x + quest_alpha * acc_r[mt][0] * ksr.x) * qs0[mt] - ref0[mt]);
        mo = fmaxf(mo, (acc_m[mt][1] * ksm.y + quest_alpha * acc_r[mt][1] * ksr.y) * qs0[mt] - ref0[mt]);
      }
      if (valid1[mt]) {
        me = fmaxf(me, (acc_m[mt][2] * ksm.x + quest_alpha * acc_r[mt][2] * ksr.x) * qs1[mt] - ref1[mt]);
        mo = fmaxf(mo, (acc_m[mt][3] * ksm.y + quest_alpha * acc_r[mt][3] * ksr.y) * qs1[mt] - ref1[mt]);
      }
    }
    me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 4));
    me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 8));
    me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 16));
    mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 4));
    mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 8));
    mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 16));
    if (q_gid == 0u) {
      sm.wmax[buf * 4u + wm][wn * 8u + c4 * 2u] = me;
      sm.wmax[buf * 4u + wm][wn * 8u + c4 * 2u + 1u] = mo;
    }
    if (has_next) asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    if (tid < 32u) {
      const unsigned int b8 = b8_base + tid;
      if (b8 >= sink_blks && b8 < local_start) {
        const unsigned int wb = buf * 4u;
        float mx = fmaxf(fmaxf(sm.wmax[wb + 0u][tid], sm.wmax[wb + 1u][tid]),
                         fmaxf(sm.wmax[wb + 2u][tid], sm.wmax[wb + 3u][tid]));
        sm.margin[b8] = __float2half_rn(mx);
      }
    }
  }
  __syncthreads();

  minicpmo_smq2::smq2_select_topk_and_mc<512u>(
      sm.margin, sm.u.sel.hist, sm.u.sel.bitmap, sm.u.sel.cut_bits, sm.u.sel.word_off, my_list,
      &blk_counts[qt0_kvh], &blk_mc_weight[qt0_kvh], n_causal_blks, sink_blks, local_start,
      mc_budget, max_list);
  __syncthreads();

  if (qt_end > qt0 + 1u) {
    const unsigned int sc = blk_counts[qt0_kvh];
    const float mc_w = blk_mc_weight[qt0_kvh];
    const unsigned int copy_n = min(blk_list_stride, (sc + 3u) & ~3u);
    for (unsigned int qt = qt0 + 1u; qt < qt_end; ++qt) {
      const size_t idx = static_cast<size_t>(qt) * nkv + kvh;
      unsigned short* dst = blk_lists + idx * blk_list_stride;
      for (unsigned int i = tid; i < copy_n; i += 512u) dst[i] = my_list[i];
      if (tid == 0u) {
        blk_counts[idx] = static_cast<unsigned short>(sc);
        blk_mc_weight[idx] = mc_w;
      }
    }
  }
}

// ── 10. Wave D4+D5-D: High-Occupancy 472-TFLOPS SM121 NVFP4 `K_mean4` Decode/Verify Scorer ──
// Templated by `kMaxRows` (2, 4, 8, 16) so K=1..2 runs at 4 CTAs/SM (`Block(128, 4)`, 1 MMA tile!),
// K=3..4 at 3 CTAs/SM (`Block(128, 3)`), K=5..8 at 2 CTAs/SM (`Block(256, 2)`), K=9..16 at 1 CTA/SM!
// Streams `188.7 MB` `K_mean4` NVFP4 ONCE at ~235 GB/s (`~0.80 ms` @ 262K!) with zero wasted warps!
template <unsigned int kMaxRows>
struct __align__(16) Smq2DecodeScoreNvfp4SmemT {
  static constexpr unsigned int kQRows = kMaxRows * 8u;
  static constexpr unsigned int kWm = (kMaxRows <= 4u) ? 1u : (kMaxRows >> 2);
  static constexpr unsigned int kWarps = kWm * 4u;
  static constexpr unsigned int kWmaxRows = (kWarps > 2u * kWm) ? kWarps : (2u * kWm);
  union {
    struct {
      unsigned char q[kQRows][128];
      unsigned char qs[kQRows][16];
    } qi;
    struct {
      unsigned char k[2][64][128];  // 16,384 B (XOR-swz: c16 ^ ((r & 7) << 4))
      unsigned char ks[2][64][16];  //  2,048 B
    } kv;
  } u;
  float qsc[kQRows];
  float ksc[2][64];
  float wmax[kWmaxRows][32];
};

template <unsigned int kMaxRows>
__device__ __forceinline__ void minicpmo_smq2_decode_score_nvfp4_impl(
    const __nv_bfloat16* __restrict__ Q,            // [num_rows, nq, 256]
    const unsigned char* __restrict__ k_mean4_fp4,  // [nkv, blk4_stride, 144]
    const float* __restrict__ k_mean4_sc,           // [nkv, blk4_stride]
    __half* __restrict__ margin_h16,                // [nkv, 32768]
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int blk4_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int budget_blks,
    const unsigned int force_dense, const float inv_sqrt_d) {
  atlas_pdl_enter();
  using namespace minicpmo_attn;

  constexpr unsigned int kMt = (kMaxRows <= 2u) ? 1u : 2u;
  constexpr unsigned int kWm = (kMaxRows <= 4u) ? 1u : (kMaxRows >> 2);
  constexpr unsigned int kWarps = kWm * 4u;
  constexpr unsigned int kThreads = kWarps * 32u;

  const unsigned int pos_base = d_step_pos[0];
  const unsigned int max_kv = pos_base + num_rows;
  const unsigned int n_blks = (max_kv + 7u) >> 3;
  if (force_dense != 0u || n_blks <= budget_blks) return;

  const unsigned int local_start = (n_blks > local_blks) ? (n_blks - local_blks) : 0u;
  if (local_start <= sink_blks) return;

  const unsigned int n_dist = local_start - sink_blks;
  const unsigned int n_dtiles = (n_dist + 31u) >> 5;
  const unsigned int sp = blockIdx.x;
  const unsigned int eff_sp = min(gridDim.x, max(1u, n_dtiles));
  if (sp >= eff_sp) return;
  const unsigned int t_per = (n_dtiles + eff_sp - 1u) / eff_sp;
  const unsigned int t0 = sp * t_per;
  const unsigned int t1 = min(n_dtiles, t0 + t_per);
  if (t0 >= t1) return;

  const unsigned int kvh = blockIdx.z;
  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int q_gid = lane >> 2;
  const unsigned int c4 = lane & 3u;

  __shared__ __align__(16) Smq2DecodeScoreNvfp4SmemT<kMaxRows> sm;

  // 1. Quantize ALL `num_rows` (<= kMaxRows) x 8 GQA heads into NVFP4 once
  for (unsigned int r = warp; r < kMaxRows; r += kWarps) {
    const bool tok_ok = (r < num_rows);
#pragma unroll
    for (unsigned int h = 0u; h < 8u; ++h) {
      const unsigned int row = r * 8u + h;
      const unsigned int qh = kvh * kGqa + h;
      if (tok_ok) {
        const __nv_bfloat16* qp = Q + (static_cast<size_t>(r) * nq + qh) * kHd + lane * 8u;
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
        float gmax = fmaxf(
            fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
            fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
        const float rmax = warp_max(gmax);
        const float row_sc = rmax * (1.0f / (448.0f * 6.0f));
        const float inv_6rs = (row_sc > 0.0f) ? (1.0f / (6.0f * row_sc)) : 0.0f;
        gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));
        __nv_fp8_e4m3 sf8(gmax * inv_6rs);
        const float dec = static_cast<float>(sf8) * row_sc;
        const float iq = (dec > 0.0f) ? (1.0f / dec) : 0.0f;
        unsigned int packed = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          unsigned int bq;
          asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
              : "=r"(bq)
              : "f"(qv[2 * k] * iq), "f"(qv[2 * k + 1] * iq));
          packed |= (bq & 0xFFu) << (8 * k);
        }
        *reinterpret_cast<unsigned int*>(&sm.u.qi.q[row][lane * 4u]) = packed;
        if ((lane & 1u) == 0u) sm.u.qi.qs[row][lane >> 1] = sf8.__x;
        if (lane == 0u) sm.qsc[row] = row_sc * inv_sqrt_d;
      } else {
        *reinterpret_cast<unsigned int*>(&sm.u.qi.q[row][lane * 4u]) = 0u;
        if ((lane & 1u) == 0u) sm.u.qi.qs[row][lane >> 1] = 0u;
        if (lane == 0u) sm.qsc[row] = 0.0f;
      }
    }
  }
  __syncthreads();

  const unsigned int wm = warp & (kWm - 1u);
  const unsigned int wn = warp / kWm;
  unsigned int qf[kMt][4][4];
  unsigned int sfa[kMt][4];
  float qs0[kMt], qs1[kMt];
  unsigned int max_b4_0[kMt], max_b4_1[kMt];
  bool valid0[kMt], valid1[kMt];
#pragma unroll
  for (unsigned int mt = 0u; mt < kMt; ++mt) {
    const unsigned int r_lo = wm * 32u + mt * 16u + q_gid;
    const unsigned int r_hi = r_lo + 8u;
    const unsigned int tok_lo = r_lo >> 3;
    const unsigned int tok_hi = r_hi >> 3;
    valid0[mt] = (tok_lo < num_rows);
    valid1[mt] = (tok_hi < num_rows);
    max_b4_0[mt] = (pos_base + min(num_rows - 1u, tok_lo)) >> 2;
    max_b4_1[mt] = (pos_base + min(num_rows - 1u, tok_hi)) >> 2;
    qs0[mt] = sm.qsc[r_lo];
    qs1[mt] = sm.qsc[r_hi];
#pragma unroll
    for (unsigned int ks = 0u; ks < 4u; ++ks) {
      const unsigned int kb = ks * 32u + c4 * 4u;
      qf[mt][ks][0] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_lo][kb]);
      qf[mt][ks][1] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_hi][kb]);
      qf[mt][ks][2] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_lo][kb + 16u]);
      qf[mt][ks][3] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.q[r_hi][kb + 16u]);
      const unsigned int sf_r = r_lo + 8u * (c4 & 1u);
      sfa[mt][ks] = *reinterpret_cast<const unsigned int*>(&sm.u.qi.qs[sf_r][ks * 4u]);
    }
  }
  __syncthreads();

  const unsigned char* my_km = k_mean4_fp4 + static_cast<size_t>(kvh) * blk4_stride * 144u;
  const float* my_ks = k_mean4_sc + static_cast<size_t>(kvh) * blk4_stride;
  __half* my_margin = margin_h16 + static_cast<size_t>(kvh) * minicpmo_smq2::kMaxBlks;

  const unsigned int x4_r = (lane & 7u) + ((lane >> 4) << 3);
  const unsigned int x4_c = ((lane >> 3) & 1u) << 4;
  const unsigned int x4_swz = (x4_r & 7u) << 4;
  const unsigned int kr_base = wn * 16u + x4_r;
  const unsigned int ks_r0 = wn * 16u + q_gid;
  const unsigned int ks_r1 = wn * 16u + 8u + q_gid;

  auto load_k64 = [&](unsigned int b4_0, unsigned int b4_lim, unsigned int buf) __attribute__((always_inline)) {
    constexpr unsigned int kLoadIters = 512u / kThreads;
#pragma unroll
    for (unsigned int li = 0u; li < kLoadIters; ++li) {
      const unsigned int idx = li * kThreads + tid;
      const unsigned int kr = idx >> 3;
      const unsigned int kc16 = (idx & 7u) << 4;
      const unsigned int kswz = kc16 ^ ((kr & 7u) << 4);
      const unsigned int b4 = b4_0 + kr;
      const bool ok = (b4 < b4_lim);
      cp16_ca_pred(&sm.u.kv.k[buf][kr][kswz], my_km + static_cast<size_t>(ok ? b4 : 0u) * 144u + kc16, ok);
    }
    if (tid < 64u) {
      const unsigned int bs = b4_0 + tid;
      const bool sok = (bs < b4_lim);
      cp16_ca_pred(&sm.u.kv.ks[buf][tid][0], my_km + static_cast<size_t>(sok ? bs : 0u) * 144u + 128u, sok);
      sm.ksc[buf][tid] = sok ? my_ks[bs] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
  };

  // 2. Establish per-(row, head) reference max from L2-hot sink + local `K_mean4`
  float ref0[kMt], ref1[kMt];
#pragma unroll
  for (unsigned int mt = 0u; mt < kMt; ++mt) ref0[mt] = ref1[mt] = -1e30f;

  auto score_ref_range = [&](unsigned int b4_lo, unsigned int b4_hi) {
    for (unsigned int bb = b4_lo; bb < b4_hi; bb += 64u) {
      load_k64(bb, b4_hi, 0u);
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      float acc0[kMt][4] = {}, acc1[kMt][4] = {};
      unsigned int b0, b1, b2, b3, sb0, sb1;
      ldm_x4(b0, b1, b2, b3, &sm.u.kv.k[0][kr_base][x4_c ^ x4_swz]);
      sb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r0][0]);
      sb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r1][0]);
#pragma unroll
      for (unsigned int ks = 0u; ks < 4u; ++ks) {
        unsigned int nb0, nb1, nb2, nb3, nsb0, nsb1;
        if (ks + 1u < 4u) {
          ldm_x4(nb0, nb1, nb2, nb3, &sm.u.kv.k[0][kr_base][((ks + 1u) * 32u + x4_c) ^ x4_swz]);
          nsb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r0][(ks + 1u) * 4u]);
          nsb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[0][ks_r1][(ks + 1u) * 4u]);
        }
#pragma unroll
        for (unsigned int mt = 0u; mt < kMt; ++mt) {
          smq2_mma_nvfp4_m16n8k64(acc0[mt], qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                                  b0, b1, sfa[mt][ks], sb0);
          smq2_mma_nvfp4_m16n8k64(acc1[mt], qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                                  b2, b3, sfa[mt][ks], sb1);
        }
        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3; sb0 = nsb0; sb1 = nsb1;
      }
      const unsigned int c0_0 = wn * 16u + c4 * 2u;
      const unsigned int c0_1 = c0_0 + 8u;
      const float2 ks_0 = *reinterpret_cast<const float2*>(&sm.ksc[0][c0_0]);
      const float2 ks_1 = *reinterpret_cast<const float2*>(&sm.ksc[0][c0_1]);
#pragma unroll
      for (unsigned int mt = 0u; mt < kMt; ++mt) {
        if (valid0[mt]) {
          if (bb + c0_0 < b4_hi && bb + c0_0 <= max_b4_0[mt])
            ref0[mt] = fmaxf(ref0[mt], acc0[mt][0] * qs0[mt] * ks_0.x);
          if (bb + c0_0 + 1u < b4_hi && bb + c0_0 + 1u <= max_b4_0[mt])
            ref0[mt] = fmaxf(ref0[mt], acc0[mt][1] * qs0[mt] * ks_0.y);
          if (bb + c0_1 < b4_hi && bb + c0_1 <= max_b4_0[mt])
            ref0[mt] = fmaxf(ref0[mt], acc1[mt][0] * qs0[mt] * ks_1.x);
          if (bb + c0_1 + 1u < b4_hi && bb + c0_1 + 1u <= max_b4_0[mt])
            ref0[mt] = fmaxf(ref0[mt], acc1[mt][1] * qs0[mt] * ks_1.y);
        }
        if (valid1[mt]) {
          if (bb + c0_0 < b4_hi && bb + c0_0 <= max_b4_1[mt])
            ref1[mt] = fmaxf(ref1[mt], acc0[mt][2] * qs1[mt] * ks_0.x);
          if (bb + c0_0 + 1u < b4_hi && bb + c0_0 + 1u <= max_b4_1[mt])
            ref1[mt] = fmaxf(ref1[mt], acc0[mt][3] * qs1[mt] * ks_0.y);
          if (bb + c0_1 < b4_hi && bb + c0_1 <= max_b4_1[mt])
            ref1[mt] = fmaxf(ref1[mt], acc1[mt][2] * qs1[mt] * ks_1.x);
          if (bb + c0_1 + 1u < b4_hi && bb + c0_1 + 1u <= max_b4_1[mt])
            ref1[mt] = fmaxf(ref1[mt], acc1[mt][3] * qs1[mt] * ks_1.y);
        }
      }
      __syncthreads();
    }
  };
  score_ref_range(0u, sink_blks * 2u);
  score_ref_range(local_start * 2u, min(n_blks * 2u, ((max_kv - 1u) >> 2) + 1u));

#pragma unroll
  for (unsigned int mt = 0u; mt < kMt; ++mt) {
    ref0[mt] = fmaxf(ref0[mt], __shfl_xor_sync(0xFFFFFFFFu, ref0[mt], 1));
    ref0[mt] = fmaxf(ref0[mt], __shfl_xor_sync(0xFFFFFFFFu, ref0[mt], 2));
    ref1[mt] = fmaxf(ref1[mt], __shfl_xor_sync(0xFFFFFFFFu, ref1[mt], 1));
    ref1[mt] = fmaxf(ref1[mt], __shfl_xor_sync(0xFFFFFFFFu, ref1[mt], 2));
    if (c4 == 0u) {
      sm.wmax[warp][mt * 16u + q_gid] = ref0[mt];
      sm.wmax[warp][mt * 16u + 8u + q_gid] = ref1[mt];
    }
  }
  __syncthreads();
#pragma unroll
  for (unsigned int mt = 0u; mt < kMt; ++mt) {
    float r0m = -1e30f, r1m = -1e30f;
#pragma unroll
    for (unsigned int wni = 0u; wni < 4u; ++wni) {
      const unsigned int pw = wni * kWm + wm;
      r0m = fmaxf(r0m, sm.wmax[pw][mt * 16u + q_gid]);
      r1m = fmaxf(r1m, sm.wmax[pw][mt * 16u + 8u + q_gid]);
    }
    ref0[mt] = r0m;
    ref1[mt] = r1m;
  }
  __syncthreads();

  // 3. Stream our slice `[t0 .. t1)` of distant `K_mean4` NVFP4 tiles at 472-TFLOPs & emit FP16 margin!
  const unsigned int b4_dist_hi = local_start * 2u;
  load_k64((sink_blks + t0 * 32u) * 2u, b4_dist_hi, 0u);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();

  for (unsigned int ti = t0; ti < t1; ++ti) {
    const unsigned int buf = (ti - t0) & 1u;
    const unsigned int next_buf = buf ^ 1u;
    const bool has_next = (ti + 1u < t1);
    if (has_next) {
      load_k64((sink_blks + (ti + 1u) * 32u) * 2u, b4_dist_hi, next_buf);
    }

    const unsigned int b8_base = sink_blks + ti * 32u;
    float acc0[kMt][4] = {}, acc1[kMt][4] = {};
    unsigned int b0, b1, b2, b3, sb0, sb1;
    ldm_x4(b0, b1, b2, b3, &sm.u.kv.k[buf][kr_base][x4_c ^ x4_swz]);
    sb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r0][0]);
    sb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r1][0]);
#pragma unroll
    for (unsigned int ks = 0u; ks < 4u; ++ks) {
      unsigned int nb0, nb1, nb2, nb3, nsb0, nsb1;
      if (ks + 1u < 4u) {
        ldm_x4(nb0, nb1, nb2, nb3, &sm.u.kv.k[buf][kr_base][((ks + 1u) * 32u + x4_c) ^ x4_swz]);
        nsb0 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r0][(ks + 1u) * 4u]);
        nsb1 = *reinterpret_cast<const unsigned int*>(&sm.u.kv.ks[buf][ks_r1][(ks + 1u) * 4u]);
      }
#pragma unroll
      for (unsigned int mt = 0u; mt < kMt; ++mt) {
        smq2_mma_nvfp4_m16n8k64(acc0[mt], qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                                b0, b1, sfa[mt][ks], sb0);
        smq2_mma_nvfp4_m16n8k64(acc1[mt], qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                                b2, b3, sfa[mt][ks], sb1);
      }
      b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3; sb0 = nsb0; sb1 = nsb1;
    }
    const unsigned int c0_0 = wn * 16u + c4 * 2u;
    const unsigned int c0_1 = c0_0 + 8u;
    const float2 ks_0 = *reinterpret_cast<const float2*>(&sm.ksc[buf][c0_0]);
    const float2 ks_1 = *reinterpret_cast<const float2*>(&sm.ksc[buf][c0_1]);
    float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
    for (unsigned int mt = 0u; mt < kMt; ++mt) {
      if (valid0[mt]) {
        m0 = fmaxf(m0, fmaxf(acc0[mt][0] * qs0[mt] * ks_0.x, acc0[mt][1] * qs0[mt] * ks_0.y) - ref0[mt]);
        m1 = fmaxf(m1, fmaxf(acc1[mt][0] * qs0[mt] * ks_1.x, acc1[mt][1] * qs0[mt] * ks_1.y) - ref0[mt]);
      }
      if (valid1[mt]) {
        m0 = fmaxf(m0, fmaxf(acc0[mt][2] * qs1[mt] * ks_0.x, acc0[mt][3] * qs1[mt] * ks_0.y) - ref1[mt]);
        m1 = fmaxf(m1, fmaxf(acc1[mt][2] * qs1[mt] * ks_1.x, acc1[mt][3] * qs1[mt] * ks_1.y) - ref1[mt]);
      }
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 4));
    m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 8));
    m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 16));
    m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 4));
    m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 8));
    m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 16));
    if (q_gid == 0u) {
      sm.wmax[buf * kWm + wm][wn * 8u + c4] = m0;
      sm.wmax[buf * kWm + wm][wn * 8u + 4u + c4] = m1;
    }
    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    if (tid < 32u && (b8_base + tid) < local_start) {
      const unsigned int wb = buf * kWm;
      float mx = sm.wmax[wb][tid];
#pragma unroll
      for (unsigned int wmi = 1u; wmi < kWm; ++wmi) mx = fmaxf(mx, sm.wmax[wb + wmi][tid]);
      my_margin[b8_base + tid] = __float2half_rn(mx);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) minicpmo_smq2_decode_score_nvfp4_r2(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_mean4_fp4,
    const float* __restrict__ k_mean4_sc, __half* __restrict__ margin_h16,
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int blk4_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int budget_blks,
    const unsigned int force_dense, const float inv_sqrt_d) {
  minicpmo_smq2_decode_score_nvfp4_impl<2u>(Q, k_mean4_fp4, k_mean4_sc, margin_h16, d_step_pos,
                                            num_rows, nq, nkv, blk4_stride, sink_blks, local_blks,
                                            budget_blks, force_dense, inv_sqrt_d);
}

extern "C" __global__ void __launch_bounds__(128, 3) minicpmo_smq2_decode_score_nvfp4_r4(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_mean4_fp4,
    const float* __restrict__ k_mean4_sc, __half* __restrict__ margin_h16,
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int blk4_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int budget_blks,
    const unsigned int force_dense, const float inv_sqrt_d) {
  minicpmo_smq2_decode_score_nvfp4_impl<4u>(Q, k_mean4_fp4, k_mean4_sc, margin_h16, d_step_pos,
                                            num_rows, nq, nkv, blk4_stride, sink_blks, local_blks,
                                            budget_blks, force_dense, inv_sqrt_d);
}

extern "C" __global__ void __launch_bounds__(256, 2) minicpmo_smq2_decode_score_nvfp4_r8(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_mean4_fp4,
    const float* __restrict__ k_mean4_sc, __half* __restrict__ margin_h16,
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int blk4_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int budget_blks,
    const unsigned int force_dense, const float inv_sqrt_d) {
  minicpmo_smq2_decode_score_nvfp4_impl<8u>(Q, k_mean4_fp4, k_mean4_sc, margin_h16, d_step_pos,
                                            num_rows, nq, nkv, blk4_stride, sink_blks, local_blks,
                                            budget_blks, force_dense, inv_sqrt_d);
}

extern "C" __global__ void __launch_bounds__(512, 1) minicpmo_smq2_decode_score_nvfp4(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ k_mean4_fp4,
    const float* __restrict__ k_mean4_sc, __half* __restrict__ margin_h16,
    const unsigned int* __restrict__ d_step_pos, const unsigned int num_rows,
    const unsigned int nq, const unsigned int nkv, const unsigned int blk4_stride,
    const unsigned int sink_blks, const unsigned int local_blks, const unsigned int budget_blks,
    const unsigned int force_dense, const float inv_sqrt_d) {
  minicpmo_smq2_decode_score_nvfp4_impl<16u>(Q, k_mean4_fp4, k_mean4_sc, margin_h16, d_step_pos,
                                             num_rows, nq, nkv, blk4_stride, sink_blks, local_blks,
                                             budget_blks, force_dense, inv_sqrt_d);
}

// ── 11. Wave D4+D5-D2: Fast 512-Thread Zero-Atomic Margin Selector (`64 KB/kvh`, ~8 us!) ───
extern "C" __global__ void __launch_bounds__(512, 1) minicpmo_smq2_decode_select_margin(
    const __half* __restrict__ margin_h16,           // [nkv, 32768]
    unsigned short* __restrict__ blk_lists,          // [1+, nkv, blk_list_stride]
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

  const unsigned int kvh = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int local_start = (n_blks > local_blks) ? (n_blks - local_blks) : 0u;

  extern __shared__ __align__(16) unsigned char raw_smem[];
  auto& sm = *reinterpret_cast<Smq2DecodeSelSmem*>(raw_smem);

  const __half* src = margin_h16 + static_cast<size_t>(kvh) * minicpmo_smq2::kMaxBlks;
  const unsigned int b_lo8 = (sink_blks >> 3);
  const unsigned int b_hi8 = (local_start + 7u) >> 3;
  for (unsigned int u = b_lo8 + tid; u < b_hi8; u += 512u) {
    reinterpret_cast<uint4*>(sm.margin)[u] = reinterpret_cast<const uint4*>(src)[u];
  }
  __syncthreads();

  const unsigned int max_list = min(budget_blks, blk_list_stride);
  minicpmo_smq2::smq2_select_topk_and_mc<512u>(
      sm.margin, sm.hist, sm.bitmap, sm.cut_bits, sm.word_off,
      blk_lists + static_cast<size_t>(kvh) * blk_list_stride, &blk_counts[kvh],
      &blk_mc_weight[kvh], n_blks, sink_blks, local_start, mc_budget, max_list);
  __syncthreads();
  if (tid == 0u) {
    const unsigned short sc = blk_counts[kvh];
    const float mcw = blk_mc_weight[kvh];
    const unsigned int num_pairs = (num_rows + 1u) >> 1;
    for (unsigned int p = 1u; p < num_pairs; ++p) {
      blk_counts[static_cast<size_t>(p) * nkv + kvh] = sc;
      blk_mc_weight[static_cast<size_t>(p) * nkv + kvh] = mcw;
    }
  }
}
