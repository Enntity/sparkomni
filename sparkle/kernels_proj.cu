// SPDX-License-Identifier: Apache-2.0
#include "kernels_minicpmo.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "pdl_launch.cuh"

#include "kernels/bf16_gemv_m32.cu"
#include "kernels/fp8_gemv_m32.cu"
#include "kernels/fp8_gemv_wide.cu"
#include "kernels/lm_head_q2_exact.cu"
#include "kernels/skinny_mma.cu"

namespace glitter::minicpmo {
namespace {

constexpr std::size_t kCublasLtWsBytes = 32ull * 1024ull * 1024ull;
constexpr int kMaxHeur = 24;

struct LtAlgoKey {
  std::uint8_t kind;  // 0=NVFP4, 1=BF16->BF16, 2=BF16->F32
  std::uint32_t mb;
  std::uint32_t n;
  std::uint32_t k;
  bool operator==(const LtAlgoKey& o) const noexcept {
    return kind == o.kind && mb == o.mb && n == o.n && k == o.k;
  }
};

struct LtPlanKey {
  std::uint8_t kind;
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  bool operator==(const LtPlanKey& o) const noexcept {
    return kind == o.kind && m == o.m && n == o.n && k == o.k;
  }
};

struct LtPlan {
  LtPlanKey key{};
  cublasLtMatmulDesc_t desc{nullptr};
  cublasLtMatrixLayout_t la{nullptr};
  cublasLtMatrixLayout_t lb{nullptr};
  cublasLtMatrixLayout_t ld{nullptr};
  cublasLtMatmulAlgo_t algo{};
};

struct LtCtx {
  std::mutex mu;
  bool initialized{false};
  bool ok{false};
  cublasLtHandle_t handle{nullptr};
  void* ws{nullptr};
  std::vector<std::pair<LtAlgoKey, cublasLtMatmulAlgo_t>> algo_cache;
  std::vector<LtPlan> plans;

  void clear_plans() {
    for (auto& p : plans) {
      if (p.ld) cublasLtMatrixLayoutDestroy(p.ld);
      if (p.lb) cublasLtMatrixLayoutDestroy(p.lb);
      if (p.la) cublasLtMatrixLayoutDestroy(p.la);
      if (p.desc) cublasLtMatmulDescDestroy(p.desc);
    }
    plans.clear();
  }

  bool ensure_init() {
    std::lock_guard<std::mutex> lk(mu);
    if (initialized) return ok;
    initialized = true;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
      handle = nullptr;
      return false;
    }
    if (cudaMalloc(&ws, kCublasLtWsBytes) != cudaSuccess) {
      cublasLtDestroy(handle);
      handle = nullptr;
      ws = nullptr;
      return false;
    }
    ok = true;
    return true;
  }

  ~LtCtx() {
    clear_plans();
    if (ws) cudaFree(ws);
    if (handle) cublasLtDestroy(handle);
  }
};

LtCtx& lt_ctx() {
  static LtCtx ctx;
  return ctx;
}

inline std::uint32_t next_pow2_clamped(std::uint32_t m, std::uint32_t lo,
                                       std::uint32_t hi) noexcept {
  if (m <= lo) return lo;
  if (m >= hi) return hi;
  std::uint32_t p = lo;
  while (p < m && p < hi) p <<= 1;
  return std::min(p, hi);
}

bool pick_best_lt_algo(LtCtx& ctx, LtAlgoKey key, cublasLtMatmulDesc_t desc,
                       cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                       cublasLtMatrixLayout_t ld, const void* a, const void* b, void* out,
                       float alpha, bool force_splitk1, cudaStream_t s,
                       cublasLtMatmulAlgo_t& out_algo) {
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (const auto& e : ctx.algo_cache) {
      if (e.first == key) {
        out_algo = e.second;
        return true;
      }
    }
  }
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
  const std::size_t ws = kCublasLtWsBytes;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                             sizeof(ws));
  cublasLtMatmulHeuristicResult_t cands[kMaxHeur]{};
  int ret = 0;
  const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(ctx.handle, desc, la, lb, ld, ld, pref,
                                                            kMaxHeur, cands, &ret);
  cublasLtMatmulPreferenceDestroy(pref);
  if (hst != CUBLAS_STATUS_SUCCESS || ret <= 0) return false;

  const float beta = 0.0f;
  cublasLtMatmulAlgo_t best = cands[0].algo;
  float best_ms = std::numeric_limits<float>::infinity();
  bool any_ok = false;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool can_time = (ret > 1) && (cudaStreamIsCapturing(s, &cap) == cudaSuccess) &&
                        (cap == cudaStreamCaptureStatusNone);
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  const bool have_ev =
      can_time && (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess);

  for (int i = 0; i < ret; ++i) {
    cublasLtMatmulAlgo_t cand = cands[i].algo;
    if (force_splitk1) {
      int one = 1;
      (void)cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one,
                                                 sizeof(one));
    }
    if (cublasLtMatmul(ctx.handle, desc, &alpha, a, la, b, lb, &beta, out, ld, out, ld, &cand,
                       ctx.ws, kCublasLtWsBytes, s) != CUBLAS_STATUS_SUCCESS) {
      continue;
    }
    any_ok = true;
    if (!have_ev) {
      best = cand;
      break;
    }
    (void)cublasLtMatmul(ctx.handle, desc, &alpha, a, la, b, lb, &beta, out, ld, out, ld, &cand,
                         ctx.ws, kCublasLtWsBytes, s);
    (void)cudaEventRecord(e0, s);
    for (int t = 0; t < 4; ++t) {
      (void)cublasLtMatmul(ctx.handle, desc, &alpha, a, la, b, lb, &beta, out, ld, out, ld, &cand,
                           ctx.ws, kCublasLtWsBytes, s);
    }
    (void)cudaEventRecord(e1, s);
    if (cudaEventSynchronize(e1) == cudaSuccess) {
      float ms = 0.0f;
      if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
        best_ms = ms;
        best = cand;
      }
    }
  }
  if (e0) cudaEventDestroy(e0);
  if (e1) cudaEventDestroy(e1);
  if (!any_ok) return false;

  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (const auto& e : ctx.algo_cache) {
      if (e.first == key) {
        out_algo = e.second;
        return true;
      }
    }
    ctx.algo_cache.emplace_back(key, best);
  }
  out_algo = best;
  return true;
}

__device__ __forceinline__ std::size_t sf_swz_off(unsigned int r, unsigned int kb,
                                                  unsigned int k_pad) {
  return (static_cast<std::size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) * 512u + (r & 31u) * 16u +
         ((r >> 5) & 3u) * 4u + (kb & 3u);
}

// ── Embedding Gather (text + optional multimodal scatter) ────────────────────
__global__ void embed_gather_kernel(const std::uint32_t* __restrict__ tok_ids,
                                    const __nv_bfloat16* __restrict__ embed_w,
                                    __nv_bfloat16* __restrict__ out, std::uint32_t num_tokens,
                                    std::uint32_t hidden_size, std::uint32_t vocab_size) {
  atlas_pdl_enter();
  const std::uint32_t t = blockIdx.x;
  if (t >= num_tokens) return;
  const std::uint32_t tok = tok_ids[t];
  const std::uint32_t n_u4 = hidden_size >> 3;
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<std::size_t>(t) * hidden_size);
  if (tok < vocab_size) {
    const uint4* src =
        reinterpret_cast<const uint4*>(embed_w + static_cast<std::size_t>(tok) * hidden_size);
    for (std::uint32_t i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = src[i];
  } else {
    for (std::uint32_t i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = make_uint4(0, 0, 0, 0);
  }
}

__global__ void embed_gather_mm_kernel(const std::uint32_t* __restrict__ tok_ids,
                                       const __nv_bfloat16* __restrict__ embed_w,
                                       const __nv_bfloat16* __restrict__ mm_feats,
                                       const std::int32_t* __restrict__ mm_map,
                                       __nv_bfloat16* __restrict__ out, std::uint32_t num_tokens,
                                       std::uint32_t hidden_size, std::uint32_t vocab_size) {
  atlas_pdl_enter();
  const std::uint32_t t = blockIdx.x;
  if (t >= num_tokens) return;
  const std::uint32_t n_u4 = hidden_size >> 3;
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<std::size_t>(t) * hidden_size);
  const std::int32_t mi = mm_map ? mm_map[t] : -1;
  if (mi >= 0 && mm_feats != nullptr) {
    const uint4* src =
        reinterpret_cast<const uint4*>(mm_feats + static_cast<std::size_t>(mi) * hidden_size);
    for (std::uint32_t i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = src[i];
  } else {
    const std::uint32_t tok = tok_ids[t];
    if (tok < vocab_size) {
      const uint4* src =
          reinterpret_cast<const uint4*>(embed_w + static_cast<std::size_t>(tok) * hidden_size);
      for (std::uint32_t i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = src[i];
    } else {
      for (std::uint32_t i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = make_uint4(0, 0, 0, 0);
    }
  }
}

// ── Qwen3.5 Offset-1 RMSNorm + Fused Residual + Optional NVFP4 Swz Quant ─────
// Specialized for H == 2048 (256 threads x 8 BF16s = 1 uint4 per lane -> 1 warp-shuffle block!).
template <bool ADD_RESID, bool QUANT_FP4>
__global__ void __launch_bounds__(256) rms_norm_offset_h2048_kernel(
    __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ normed_out,
    std::uint8_t* __restrict__ q_out, std::uint8_t* __restrict__ sf_swz_out,
    std::uint8_t* __restrict__ sf_lin_opt, std::uint32_t rows, float eps, float inv_g_a) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  if constexpr (QUANT_FP4) {
    if (r >= rows) {
      // Zero-fill padded scale rows (m_pad up to 128) for cuBLASLt!
      const std::uint32_t kb = tid >> 1;
      if ((lane & 7u) == 0u && kb < 128u) {
        *reinterpret_cast<std::uint32_t*>(sf_swz_out + sf_swz_off(r, kb, 128u)) = 0u;
      }
      return;
    }
  } else {
    if (r >= rows) return;
  }

  __shared__ float s_wsum[8];
  const std::size_t off8 = static_cast<std::size_t>(r) * 256u + tid;
  uint4 hv = reinterpret_cast<const uint4*>(hidden)[off8];
  const uint4 wv = reinterpret_cast<const uint4*>(w)[tid];
  float xv[8], wf[8];
  float sq = 0.0f;

  if constexpr (ADD_RESID) {
    const uint4 sv = reinterpret_cast<const uint4*>(src)[off8];
    const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 new_h;
    auto* nhb = reinterpret_cast<__nv_bfloat162*>(&new_h);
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
      sq += sm.x * sm.x + sm.y * sm.y;
    }
    reinterpret_cast<uint4*>(hidden)[off8] = new_h;
  } else {
    const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 hf = __bfloat1622float2(hb[i]);
      const float2 w2 = __bfloat1622float2(wb[i]);
      xv[2 * i] = hf.x;
      xv[2 * i + 1] = hf.y;
      wf[2 * i] = w2.x;
      wf[2 * i + 1] = w2.y;
      sq += hf.x * hf.x + hf.y * hf.y;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0u) s_wsum[warp] = sq;
  __syncthreads();
  if (tid < 8u) {
    float tot = s_wsum[tid];
    tot += __shfl_xor_sync(0xFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFu, tot, 1);
    if (tid == 0u) s_wsum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();
  const float inv_rms = s_wsum[0];

  float y[8];
  float amax = 0.0f;
  uint4 out_v;
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float y0 = xv[2 * i] * inv_rms * (1.0f + wf[2 * i]);
    const float y1 = xv[2 * i + 1] * inv_rms * (1.0f + wf[2 * i + 1]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
    ob[i] = b2;
    if constexpr (QUANT_FP4) {
      const float2 f2 = __bfloat1622float2(b2);
      y[2 * i] = f2.x;
      y[2 * i + 1] = f2.y;
      amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
  }
  if (normed_out != nullptr) {
    reinterpret_cast<uint4*>(normed_out)[off8] = out_v;
  }

  if constexpr (QUANT_FP4) {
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
    reinterpret_cast<std::uint32_t*>(q_out + static_cast<std::size_t>(r) * 1024u)[tid] = packed;
    const std::uint32_t kb = tid >> 1;
    if (sf_lin_opt != nullptr && (tid & 1u) == 0u) {
      sf_lin_opt[static_cast<std::size_t>(r) * 128u + kb] = static_cast<std::uint8_t>(s0);
    }
    const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6);
    if ((lane & 7u) == 0u) {
      const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      *reinterpret_cast<std::uint32_t*>(sf_swz_out + sf_swz_off(r, kb, 128u)) = sw;
    }
  }
}

__global__ void rms_norm_offset_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ w,
                                               __nv_bfloat16* __restrict__ out,
                                               std::uint32_t rows, std::uint32_t dim, float eps) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const std::uint32_t tid = threadIdx.x;
  const __nv_bfloat16* xr = x + static_cast<std::size_t>(r) * dim;
  __nv_bfloat16* orow = out + static_cast<std::size_t>(r) * dim;
  float sq = 0.0f;
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float v = __bfloat162float(xr[i]);
    sq += v * v;
  }
  __shared__ float s_w[8];
  const std::uint32_t warp = tid >> 5, lane = tid & 31u;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0u) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0u) {
    float t = 0.0f;
    for (unsigned i = 0u; i < (blockDim.x >> 5); ++i) t += s_w[i];
    s_w[0] = rsqrtf(t / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = s_w[0];
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    orow[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv_rms * (1.0f + __bfloat162float(w[i])));
  }
}

// ── Coalesced Warp-Row NVFP4 Quantizers + Swizzle ────────────────────────────
__global__ void __launch_bounds__(64) quant_fp4_swz_tiled_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ q_out,
    std::uint8_t* __restrict__ s_swz_out, std::uint32_t rows, std::uint32_t K, float inv_g_a) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t t = blockIdx.x * 64u + threadIdx.x;
  const std::uint32_t kb = t >> 1;
  const std::uint32_t k_blks = K >> 4;
  const std::uint32_t k_pad = (k_blks + 3u) & ~3u;
  const std::uint32_t lane = threadIdx.x & 31u;

  unsigned int s0 = 0u;
  if (r < rows && kb < k_blks) {
    const uint4 wv = *reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(r) * K + static_cast<std::size_t>(t) * 8u);
    const unsigned int w[4] = {wv.x, wv.y, wv.z, wv.w};
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[2 * k] = __uint_as_float(w[k] << 16);
      v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    __nv_fp8_e4m3 f8(amax * inv_g6);
    s0 = static_cast<unsigned int>(f8.__x);
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int packed = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned int b;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b)
          : "f"(__fmul_rn(v[2 * k], inv)), "f"(__fmul_rn(v[2 * k + 1], inv)));
      packed |= b << (8 * k);
    }
    reinterpret_cast<std::uint32_t*>(q_out + static_cast<std::size_t>(r) * (K >> 1))[t] = packed;
  } else {
    (void)__shfl_xor_sync(0xFFFFFFFFu, 0.0f, 1);
  }
  const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
  const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
  const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6);
  if ((lane & 7u) == 0u && kb < k_pad) {
    const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<std::uint32_t*>(s_swz_out + sf_swz_off(r, kb, k_pad)) = sw;
  }
}

__global__ void swizzle_nvfp4_scales_kernel(const std::uint8_t* __restrict__ src,
                                            std::uint8_t* __restrict__ dst, std::uint32_t rows,
                                            std::uint32_t k_blks, std::uint32_t k_pad) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t kb = blockIdx.x * blockDim.x + threadIdx.x;
  if (kb >= k_pad) return;
  const std::uint8_t v =
      (r < rows && kb < k_blks) ? src[static_cast<std::size_t>(r) * k_blks + kb] : 0u;
  dst[sf_swz_off(r, kb, k_pad)] = v;
}

// Fused GDN gated RMSNorm (w * silu(z), 32 heads x 128 = 4096) -> NVFP4 + 128x4 swz scales!
// Supports direct strided Z reading (`z_row_stride = 12288`) to avoid copying Z out of QKVZ!
__global__ void __launch_bounds__(256) gdn_gated_rms_silu_quant_fp4_d128_h32_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ z,
    std::uint32_t z_row_stride, const __nv_bfloat16* __restrict__ w, std::uint8_t* __restrict__ q_out,
    std::uint8_t* __restrict__ sf_swz_out, std::uint32_t rows, float eps, float inv_g_a) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  constexpr std::uint32_t kPad = 256u;  // 4096 / 16 = 256 blocks

  if (r >= rows) {
    // Zero-fill padded scale rows
    for (std::uint32_t kb = tid * 4u; kb < kPad; kb += 256u * 4u) {
      *reinterpret_cast<std::uint32_t*>(sf_swz_out + sf_swz_off(r, kb, kPad)) = 0u;
    }
    return;
  }

  // 256 threads = 8 warps. Each warp handles 4 heads sequentially (4 * 8 = 32 heads = 4096 dims).
  // Inside 1 head (128 dims), 32 lanes x 4 BF16s = 128 dims -> 1 warp per head, zero __syncthreads!
  const std::uint32_t warp = tid >> 5;
  const float inv_g6 = inv_g_a * (1.0f / 6.0f);
  const float g_a = __frcp_rn(inv_g_a);

#pragma unroll
  for (std::uint32_t hi = 0u; hi < 4u; ++hi) {
    const std::uint32_t h = warp * 4u + hi;
    const std::size_t xoff = static_cast<std::size_t>(r) * 4096u + h * 128u + lane * 4u;
    const std::size_t zoff = static_cast<std::size_t>(r) * z_row_stride + h * 128u + lane * 4u;
    const uint2 xv = *reinterpret_cast<const uint2*>(x + xoff);
    const uint2 zv = *reinterpret_cast<const uint2*>(z + zoff);
    const uint2 wv = *reinterpret_cast<const uint2*>(w + lane * 4u);
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zv.x));
    const float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zv.y));
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    float xs[4] = {x0.x, x0.y, x1.x, x1.y};
    float zs[4] = {z0.x, z0.y, z1.x, z1.y};
    float ws[4] = {w0.x, w0.y, w1.x, w1.y};
    float sq = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float y[4];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float silu_z = zs[k] * __frcp_rn(1.0f + __expf(-zs[k]));
      y[k] = __bfloat162float(__float2bfloat16(xs[k] * inv_rms * ws[k] * silu_z));
      amax = fmaxf(amax, fabsf(y[k]));
    }
    // 4 lanes x 4 values = 16 values = 1 NVFP4 block!
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    __nv_fp8_e4m3 f8(amax * inv_g6);
    const unsigned int s0 = static_cast<unsigned int>(f8.__x);
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int b0, b1;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b0)
        : "f"(__fmul_rn(y[0], inv)), "f"(__fmul_rn(y[1], inv)));
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b1)
        : "f"(__fmul_rn(y[2], inv)), "f"(__fmul_rn(y[3], inv)));
    const std::uint16_t p16 = static_cast<std::uint16_t>(b0 | (b1 << 8));
    reinterpret_cast<std::uint16_t*>(q_out + static_cast<std::size_t>(r) * 2048u + h * 64u)[lane] =
        p16;
    // Every 4 lanes = 1 block; 16 lanes = 4 blocks -> pack 4 scales into 1 uint32 store
    const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8);
    const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12);
    if ((lane & 15u) == 0u) {
      const std::uint32_t kb = h * 8u + (lane >> 2);
      const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      *reinterpret_cast<std::uint32_t*>(sf_swz_out + sf_swz_off(r, kb, kPad)) = sw;
    }
  }
}

__global__ void gdn_gated_rms_silu_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ z,
                                               std::uint32_t z_row_stride,
                                               const __nv_bfloat16* __restrict__ w,
                                               __nv_bfloat16* __restrict__ out,
                                               std::uint32_t rows, std::uint32_t nv,
                                               std::uint32_t hd, float eps) {
  atlas_pdl_enter();
  const std::uint32_t h_idx = blockIdx.x;
  if (h_idx >= rows * nv) return;
  const std::uint32_t d = threadIdx.x;
  if (d >= hd) return;
  const std::uint32_t r = h_idx / nv;
  const std::uint32_t vh = h_idx % nv;
  const std::size_t off = static_cast<std::size_t>(h_idx) * hd + d;
  const std::size_t zoff = static_cast<std::size_t>(r) * z_row_stride + static_cast<std::size_t>(vh) * hd + d;
  const float xv = __bfloat162float(x[off]);
  float sq = xv * xv;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
  __shared__ float ws[4];
  if ((d & 31u) == 0u) ws[d >> 5] = sq;
  __syncthreads();
  const float inv_rms = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / static_cast<float>(hd) + eps);
  const float zv = __bfloat162float(z[zoff]);
  const float silu_z = zv / (1.0f + __expf(-zv));
  out[off] = __float2bfloat16_rn(xv * inv_rms * __bfloat162float(w[d]) * silu_z);
}

__global__ void __launch_bounds__(64) sigmoid_gate_mul_quant_fp4_tiled_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ g,
    std::uint8_t* __restrict__ q_out, std::uint8_t* __restrict__ sf_swz_out, std::uint32_t rows,
    std::uint32_t K, float inv_g_a) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t t = blockIdx.x * 64u + threadIdx.x;
  const std::uint32_t kb = t >> 1;
  const std::uint32_t k_blks = K >> 4;
  const std::uint32_t k_pad = (k_blks + 3u) & ~3u;
  const std::uint32_t lane = threadIdx.x & 31u;

  unsigned int s0 = 0u;
  if (r < rows && kb < k_blks) {
    const std::size_t off = static_cast<std::size_t>(r) * K + static_cast<std::size_t>(t) * 8u;
    const uint4 av = *reinterpret_cast<const uint4*>(a + off);
    const uint4 gv = *reinterpret_cast<const uint4*>(g + off);
    const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
    const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 af = __bfloat1622float2(ab[k]);
      const float2 gf = __bfloat1622float2(gb[k]);
      v[2 * k] = af.x * __frcp_rn(1.0f + __expf(-gf.x));
      v[2 * k + 1] = af.y * __frcp_rn(1.0f + __expf(-gf.y));
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    __nv_fp8_e4m3 f8(amax * inv_g6);
    s0 = static_cast<unsigned int>(f8.__x);
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int packed = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned int b;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b)
          : "f"(__fmul_rn(v[2 * k], inv)), "f"(__fmul_rn(v[2 * k + 1], inv)));
      packed |= b << (8 * k);
    }
    reinterpret_cast<std::uint32_t*>(q_out + static_cast<std::size_t>(r) * (K >> 1))[t] = packed;
  } else {
    (void)__shfl_xor_sync(0xFFFFFFFFu, 0.0f, 1);
  }
  const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
  const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
  const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6);
  if ((lane & 7u) == 0u && kb < k_pad) {
    const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<std::uint32_t*>(sf_swz_out + sf_swz_off(r, kb, k_pad)) = sw;
  }
}

__global__ void sigmoid_gate_mul_vec8_kernel(const __nv_bfloat16* __restrict__ a,
                                             const __nv_bfloat16* __restrict__ g,
                                             __nv_bfloat16* __restrict__ out,
                                             std::uint32_t nvec8) {
  atlas_pdl_enter();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nvec8) return;
  const uint4 av = reinterpret_cast<const uint4*>(a)[i];
  const uint4 gv = reinterpret_cast<const uint4*>(g)[i];
  const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
  const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
  uint4 ov;
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 af = __bfloat1622float2(ab[k]);
    const float2 gf = __bfloat1622float2(gb[k]);
    ob[k] = __floats2bfloat162_rn(af.x * __frcp_rn(1.0f + __expf(-gf.x)),
                                  af.y * __frcp_rn(1.0f + __expf(-gf.y)));
  }
  reinterpret_cast<uint4*>(out)[i] = ov;
}

__global__ void __launch_bounds__(64) silu_mul_quant_fp4_tiled_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    std::uint8_t* __restrict__ q_out, std::uint8_t* __restrict__ sf_swz_out, std::uint32_t rows,
    std::uint32_t I, float inv_g_a) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t t = blockIdx.x * 64u + threadIdx.x;
  const std::uint32_t kb = t >> 1;
  const std::uint32_t k_blks = I >> 4;
  const std::uint32_t k_pad = (k_blks + 3u) & ~3u;
  const std::uint32_t lane = threadIdx.x & 31u;

  unsigned int s0 = 0u;
  if (r < rows && kb < k_blks) {
    const std::size_t off = static_cast<std::size_t>(r) * I + static_cast<std::size_t>(t) * 8u;
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + off);
    const uint4 uv = *reinterpret_cast<const uint4*>(up + off);
    const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const auto* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 gf = __bfloat1622float2(gb[k]);
      const float2 uf = __bfloat1622float2(ub[k]);
      v[2 * k] = gf.x * __frcp_rn(1.0f + __expf(-gf.x)) * uf.x;
      v[2 * k + 1] = gf.y * __frcp_rn(1.0f + __expf(-gf.y)) * uf.y;
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    __nv_fp8_e4m3 f8(amax * inv_g6);
    s0 = static_cast<unsigned int>(f8.__x);
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int packed = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned int b;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b)
          : "f"(__fmul_rn(v[2 * k], inv)), "f"(__fmul_rn(v[2 * k + 1], inv)));
      packed |= b << (8 * k);
    }
    reinterpret_cast<std::uint32_t*>(q_out + static_cast<std::size_t>(r) * (I >> 1))[t] = packed;
  } else {
    (void)__shfl_xor_sync(0xFFFFFFFFu, 0.0f, 1);
  }
  const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
  const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
  const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6);
  if ((lane & 7u) == 0u && kb < k_pad) {
    const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<std::uint32_t*>(sf_swz_out + sf_swz_off(r, kb, k_pad)) = sw;
  }
}

__global__ void __launch_bounds__(64) silu_mul_packed_quant_fp4_tiled_kernel(
    const __nv_bfloat16* __restrict__ gate_up, std::uint8_t* __restrict__ q_out,
    std::uint8_t* __restrict__ sf_swz_out, std::uint32_t rows, std::uint32_t I, float scale_g,
    float scale_u, float inv_g_a) {
  atlas_pdl_enter();
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t t = blockIdx.x * 64u + threadIdx.x;
  const std::uint32_t kb = t >> 1;
  const std::uint32_t k_blks = I >> 4;
  const std::uint32_t k_pad = (k_blks + 3u) & ~3u;
  const std::uint32_t lane = threadIdx.x & 31u;

  unsigned int s0 = 0u;
  if (r < rows && kb < k_blks) {
    const std::size_t row_base = static_cast<std::size_t>(r) * (2u * I);
    const std::size_t col = static_cast<std::size_t>(t) * 8u;
    const uint4 gv = *reinterpret_cast<const uint4*>(gate_up + row_base + col);
    const uint4 uv = *reinterpret_cast<const uint4*>(gate_up + row_base + I + col);
    const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const auto* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 gf = __bfloat1622float2(gb[k]);
      const float2 uf = __bfloat1622float2(ub[k]);
      const float g0 = gf.x * scale_g, g1 = gf.y * scale_g;
      const float u0 = uf.x * scale_u, u1 = uf.y * scale_u;
      v[2 * k] = g0 * __frcp_rn(1.0f + __expf(-g0)) * u0;
      v[2 * k + 1] = g1 * __frcp_rn(1.0f + __expf(-g1)) * u1;
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    __nv_fp8_e4m3 f8(amax * inv_g6);
    s0 = static_cast<unsigned int>(f8.__x);
    const float dec = __fmul_rn(static_cast<float>(f8), g_a);
    const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
    unsigned int packed = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned int b;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(b)
          : "f"(__fmul_rn(v[2 * k], inv)), "f"(__fmul_rn(v[2 * k + 1], inv)));
      packed |= b << (8 * k);
    }
    reinterpret_cast<std::uint32_t*>(q_out + static_cast<std::size_t>(r) * (I >> 1))[t] = packed;
  } else {
    (void)__shfl_xor_sync(0xFFFFFFFFu, 0.0f, 1);
  }
  const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
  const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
  const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6);
  if ((lane & 7u) == 0u && kb < k_pad) {
    const std::uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<std::uint32_t*>(sf_swz_out + sf_swz_off(r, kb, k_pad)) = sw;
  }
}

__device__ __forceinline__ uint4 proj_ld_ca16(const void* p) {
  uint4 v;
  asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// ── Multi-Row BF16->F32 GEMV for MoE Router (`M <= 16`, 64 CTAs x 4 warps = 256 experts!) ──
// Uses 64 CTAs (saturates all 48 GB10 SMs vs 32 CTAs before) + `.ca.L2::256B` 128-bit loads!
__global__ void __launch_bounds__(128) bf16_gemv_f32_multirow_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ C, std::uint32_t M, std::uint32_t N, std::uint32_t K) {
  atlas_pdl_enter();
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t n = blockIdx.x * 4u + warp;
  if (n >= N) return;

  const std::uint32_t k8 = K >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(W + static_cast<std::size_t>(n) * K);
  const uint4* av = reinterpret_cast<const uint4*>(A);
  float acc[16];
#pragma unroll
  for (std::uint32_t r = 0u; r < 16u; ++r) acc[r] = 0.0f;

  for (std::uint32_t i = lane; i < k8; i += 32u) {
    const uint4 w4 = proj_ld_ca16(&wv[i]);
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float2 wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
    for (std::uint32_t r = 0u; r < M; ++r) {
      const uint4 a4 = __ldg(&av[static_cast<std::size_t>(r) * k8 + i]);
      const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&a4);
      float s = acc[r];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 af = __bfloat1622float2(ab[j]);
        s = fmaf(af.x, wf[j].x, s);
        s = fmaf(af.y, wf[j].y, s);
      }
      acc[r] = s;
    }
  }
  for (std::uint32_t r = 0u; r < M; ++r) {
    float s = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0u) C[static_cast<std::size_t>(r) * N + n] = s;
  }
}

// ── 3-Stage Vectorized GPU Top-K Selection (CUDA-Graph Safe, ~0.02 ms K=1!) ──
// Scratch per row inside `TopKEntry block_scratch[num_rows * 16384]`:
//   [0..3]       : header (`row_max_ord`, `cnt0`, `cnt1`, `cnt2`, `global_top1_idx`)
//   [4..67]      : 32 CTAs x top-2 guaranteed fallback (`64` entries)
//   [128..639]   : bucket 0 (`v >= mx - 3.0`, cap 512)
//   [640..1151]  : bucket 1 (`mx - 10.0 <= v < mx - 3.0`, cap 512)
//   [1152..1663] : bucket 2 (`mx - 24.0 <= v < mx - 10.0`, cap 512)
constexpr std::uint32_t kTopKFastCtas = 32u;
constexpr std::uint32_t kTopKRowStride = 16384u;
constexpr std::uint32_t kTopKBucketCap = 512u;

struct TopKRowHdr {
  int row_max_ord;
  std::uint32_t cnt0;
  std::uint32_t cnt1;
  std::uint32_t cnt2;
  std::uint32_t top1_idx;
  float top1_val;
  std::uint32_t pad[2];
};

__device__ __forceinline__ int tk_float_to_ord(float f) {
  int b = __float_as_int(f);
  return (b >= 0) ? b : (b ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float tk_ord_to_float(int u) {
  return __int_as_float((u >= 0) ? u : (u ^ 0x7FFFFFFF));
}

__device__ __forceinline__ bool tk_better(float v0, std::uint32_t i0, float v1, std::uint32_t i1) {
  return (v0 > v1) || (v0 == v1 && i0 < i1);
}

__global__ void topk_fast_init_kernel(TopKEntry* __restrict__ scratch, std::uint32_t num_rows) {
  atlas_pdl_enter();
  const std::uint32_t r = threadIdx.x;
  if (r < num_rows) {
    auto* hdr = reinterpret_cast<TopKRowHdr*>(scratch + static_cast<std::size_t>(r) * kTopKRowStride);
    hdr->row_max_ord = tk_float_to_ord(-FLT_MAX);
    hdr->cnt0 = 0u;
    hdr->cnt1 = 0u;
    hdr->cnt2 = 0u;
    hdr->top1_idx = 0xFFFFFFFFu;
    hdr->top1_val = -FLT_MAX;
  }
}

__global__ void __launch_bounds__(256) topk_fast_max_kernel(
    const __nv_bfloat16* __restrict__ logits, TopKEntry* __restrict__ scratch,
    std::uint32_t num_rows, std::uint32_t vocab_size,
    const std::uint32_t* __restrict__ d_suppress_tok, bool per_row_suppress) {
  atlas_pdl_enter();
  const std::uint32_t row = blockIdx.y;
  if (row >= num_rows) return;
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t suppress =
      d_suppress_tok ? (per_row_suppress ? d_suppress_tok[row]
                                         : (row == 0u ? d_suppress_tok[0] : 0xFFFFFFFFu))
                     : 0xFFFFFFFFu;

  const __nv_bfloat16* row_ptr = logits + static_cast<std::size_t>(row) * vocab_size;
  const std::uint32_t n_vec = vocab_size >> 3;
  const std::uint32_t stride_v = gridDim.x * 256u;

  float v0 = -FLT_MAX, v1 = -FLT_MAX;
  std::uint32_t i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu;
  auto push_cand = [&](float v, std::uint32_t id) {
    if (id == suppress) return;
    if (tk_better(v, id, v0, i0)) {
      v1 = v0;
      i1 = i0;
      v0 = v;
      i0 = id;
    } else if (tk_better(v, id, v1, i1)) {
      v1 = v;
      i1 = id;
    }
  };

  if ((reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u) {
    const auto* rv = reinterpret_cast<const uint4*>(row_ptr);
    for (std::uint32_t vi = blk * 256u + tid; vi < n_vec; vi += stride_v) {
      const uint4 raw = rv[vi];
      const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const std::uint32_t base = vi << 3;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(bp[j]);
        push_cand(f.x, base + 2u * j);
        push_cand(f.y, base + 2u * j + 1u);
      }
    }
    if (blk == 0u) {
      for (std::uint32_t idx = (n_vec << 3) + tid; idx < vocab_size; idx += 256u) {
        push_cand(__bfloat162float(row_ptr[idx]), idx);
      }
    }
  } else {
    for (std::uint32_t idx = blk * 256u + tid; idx < vocab_size; idx += stride_v) {
      push_cand(__bfloat162float(row_ptr[idx]), idx);
    }
  }

  // Warp reduce top-2
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov0 = __shfl_down_sync(0xFFFFFFFFu, v0, off);
    const std::uint32_t oi0 = __shfl_down_sync(0xFFFFFFFFu, i0, off);
    const float ov1 = __shfl_down_sync(0xFFFFFFFFu, v1, off);
    const std::uint32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, i1, off);
    if (oi0 != 0xFFFFFFFFu) push_cand(ov0, oi0);
    if (oi1 != 0xFFFFFFFFu) push_cand(ov1, oi1);
  }
  __shared__ float s_v0[8], s_v1[8];
  __shared__ std::uint32_t s_i0[8], s_i1[8];
  if (lane == 0u) {
    s_v0[warp] = v0;
    s_i0[warp] = i0;
    s_v1[warp] = v1;
    s_i1[warp] = i1;
  }
  __syncthreads();
  if (tid == 0u) {
    float bv0 = -FLT_MAX, bv1 = -FLT_MAX;
    std::uint32_t bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu;
    auto push_b = [&](float v, std::uint32_t id) {
      if (id == 0xFFFFFFFFu) return;
      if (tk_better(v, id, bv0, bi0)) {
        bv1 = bv0;
        bi1 = bi0;
        bv0 = v;
        bi0 = id;
      } else if (tk_better(v, id, bv1, bi1)) {
        bv1 = v;
        bi1 = id;
      }
    };
    for (int w = 0; w < 8; ++w) {
      push_b(s_v0[w], s_i0[w]);
      push_b(s_v1[w], s_i1[w]);
    }
    TopKEntry* row_sc = scratch + static_cast<std::size_t>(row) * kTopKRowStride;
    auto* hdr = reinterpret_cast<TopKRowHdr*>(row_sc);
    row_sc[4u + blk * 2u + 0u] = TopKEntry{bv0, bi0};
    row_sc[4u + blk * 2u + 1u] = TopKEntry{bv1, bi1};
    atomicMax(&hdr->row_max_ord, tk_float_to_ord(bv0));
  }
}

__global__ void __launch_bounds__(256) topk_fast_collect_kernel(
    const __nv_bfloat16* __restrict__ logits, TopKEntry* __restrict__ scratch,
    std::uint32_t num_rows, std::uint32_t vocab_size,
    const std::uint32_t* __restrict__ d_suppress_tok, bool per_row_suppress) {
  atlas_pdl_enter();
  const std::uint32_t row = blockIdx.y;
  if (row >= num_rows) return;
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t suppress =
      d_suppress_tok ? (per_row_suppress ? d_suppress_tok[row]
                                         : (row == 0u ? d_suppress_tok[0] : 0xFFFFFFFFu))
                     : 0xFFFFFFFFu;

  TopKEntry* row_sc = scratch + static_cast<std::size_t>(row) * kTopKRowStride;
  auto* hdr = reinterpret_cast<TopKRowHdr*>(row_sc);
  const float mx = tk_ord_to_float(hdr->row_max_ord);
  const float t0 = mx - 3.0f;
  const float t1 = mx - 10.0f;
  const float t2 = mx - 24.0f;

  TopKEntry* b0 = row_sc + 128u;
  TopKEntry* b1 = b0 + kTopKBucketCap;
  TopKEntry* b2 = b1 + kTopKBucketCap;

  auto emit = [&](float v, std::uint32_t id) {
    if (id == suppress || v < t2) return;
    if (v >= t0) {
      const std::uint32_t p = atomicAdd(&hdr->cnt0, 1u);
      if (p < kTopKBucketCap) b0[p] = TopKEntry{v, id};
    } else if (v >= t1) {
      const std::uint32_t p = atomicAdd(&hdr->cnt1, 1u);
      if (p < kTopKBucketCap) b1[p] = TopKEntry{v, id};
    } else {
      const std::uint32_t p = atomicAdd(&hdr->cnt2, 1u);
      if (p < kTopKBucketCap) b2[p] = TopKEntry{v, id};
    }
  };

  const __nv_bfloat16* row_ptr = logits + static_cast<std::size_t>(row) * vocab_size;
  const std::uint32_t n_vec = vocab_size >> 3;
  const std::uint32_t stride_v = gridDim.x * 256u;

  if ((reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u) {
    const auto* rv = reinterpret_cast<const uint4*>(row_ptr);
    for (std::uint32_t vi = blk * 256u + tid; vi < n_vec; vi += stride_v) {
      const uint4 raw = rv[vi];
      const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const std::uint32_t base = vi << 3;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(bp[j]);
        emit(f.x, base + 2u * j);
        emit(f.y, base + 2u * j + 1u);
      }
    }
    if (blk == 0u) {
      for (std::uint32_t idx = (n_vec << 3) + tid; idx < vocab_size; idx += 256u) {
        emit(__bfloat162float(row_ptr[idx]), idx);
      }
    }
  } else {
    for (std::uint32_t idx = blk * 256u + tid; idx < vocab_size; idx += stride_v) {
      emit(__bfloat162float(row_ptr[idx]), idx);
    }
  }
}

__global__ void __launch_bounds__(256) topk_fast_sort_kernel(
    const TopKEntry* __restrict__ scratch, TopKEntry* __restrict__ out, std::uint32_t num_rows,
    std::uint32_t k) {
  atlas_pdl_enter();
  const std::uint32_t row = blockIdx.x;
  if (row >= num_rows) return;
  const std::uint32_t tid = threadIdx.x;

  const TopKEntry* row_sc = scratch + static_cast<std::size_t>(row) * kTopKRowStride;
  const auto* hdr = reinterpret_cast<const TopKRowHdr*>(row_sc);
  const TopKEntry* cta_top2 = row_sc + 4u;
  const TopKEntry* b0 = row_sc + 128u;
  const TopKEntry* b1 = b0 + kTopKBucketCap;
  const TopKEntry* b2 = b1 + kTopKBucketCap;

  // Compute exact guaranteed global top-1 from the 32 CTA winners (never lost even on flat logits!)
  __shared__ TopKEntry s_top1;
  if (tid == 0u) {
    float bv = -FLT_MAX;
    std::uint32_t bi = 0xFFFFFFFFu;
    for (std::uint32_t i = 0u; i < kTopKFastCtas * 2u; ++i) {
      const TopKEntry e = cta_top2[i];
      if (e.idx != 0xFFFFFFFFu && tk_better(e.val, e.idx, bv, bi)) {
        bv = e.val;
        bi = e.idx;
      }
    }
    s_top1 = TopKEntry{bv, bi};
  }
  __syncthreads();

  const std::uint32_t top1_id = s_top1.idx;
  const std::uint32_t c0 = min(hdr->cnt0, kTopKBucketCap);
  const std::uint32_t c1 = (c0 < k + 4u) ? min(hdr->cnt1, kTopKBucketCap) : 0u;
  const std::uint32_t c2 = (c0 + c1 < k + 4u) ? min(hdr->cnt2, kTopKBucketCap) : 0u;
  const bool add_fallback = (c0 + c1 + c2 < k + 4u);

  constexpr std::uint32_t kSortN = 1024u;
  __shared__ TopKEntry s_arr[kSortN];
  for (std::uint32_t i = tid; i < kSortN; i += 256u) {
    s_arr[i] = TopKEntry{-FLT_MAX, 0xFFFFFFFFu};
  }
  __syncthreads();

  // Slot 0 = exact global top-1; fill remaining slots skipping duplicate top1_id
  if (tid == 0u) s_arr[0] = s_top1;
  std::uint32_t off = 1u;
  for (std::uint32_t i = tid; i < c0; i += 256u) {
    const TopKEntry e = b0[i];
    if (e.idx != top1_id && off + i < kSortN) s_arr[off + i] = e;
  }
  off += c0;
  for (std::uint32_t i = tid; i < c1; i += 256u) {
    const TopKEntry e = b1[i];
    if (e.idx != top1_id && off + i < kSortN) s_arr[off + i] = e;
  }
  off += c1;
  for (std::uint32_t i = tid; i < c2; i += 256u) {
    const TopKEntry e = b2[i];
    if (e.idx != top1_id && off + i < kSortN) s_arr[off + i] = e;
  }
  off += c2;
  if (add_fallback) {
    for (std::uint32_t i = tid; i < kTopKFastCtas * 2u; i += 256u) {
      const TopKEntry e = cta_top2[i];
      if (e.idx != top1_id && e.idx != 0xFFFFFFFFu && off + i < kSortN) {
        // Avoid duplicating items already captured in buckets (v >= mx - 24.0)
        const float t2 = tk_ord_to_float(hdr->row_max_ord) - 24.0f;
        if (e.val < t2) s_arr[off + i] = e;
      }
    }
  }
  __syncthreads();

  // Determine minimal power-of-2 bitonic sort length covering `off + (add_fallback ? 64 : 0)`
  std::uint32_t used = off + (add_fallback ? (kTopKFastCtas * 2u) : 0u);
  std::uint32_t sort_n = 128u;
  while (sort_n < used && sort_n < kSortN) sort_n <<= 1;

  // Parallel 256-thread bitonic sort descending by val (tie-break ascending idx)
  for (std::uint32_t size = 2u; size <= sort_n; size <<= 1) {
    for (std::uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
      for (std::uint32_t p = tid; p < (sort_n >> 1); p += 256u) {
        const std::uint32_t pos = ((p / stride) * (stride << 1)) + (p % stride);
        const std::uint32_t partner = pos + stride;
        const bool desc = ((pos & size) == 0u);
        const TopKEntry a = s_arr[pos];
        const TopKEntry b = s_arr[partner];
        const bool a_better = tk_better(a.val, a.idx, b.val, b.idx);
        if (desc ? (!a_better) : a_better) {
          s_arr[pos] = b;
          s_arr[partner] = a;
        }
      }
      __syncthreads();
    }
  }

  if (tid < k) {
    out[static_cast<std::size_t>(row) * k + tid] = s_arr[tid];
  }
}

void cublaslt_bf16_gemm(const void* a_bf16, const void* w_bf16, void* c_ptr, cudaDataType_t c_type,
                        std::uint32_t M, std::uint32_t N, std::uint32_t K, cudaStream_t s) {
  auto& ctx = lt_ctx();
  if (!ctx.ensure_init()) return;

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, ld = nullptr;
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&ld, c_type, N, M, N);

  const std::uint8_t kind = (c_type == CUDA_R_32F) ? 2u : 1u;
  const std::uint32_t mb = next_pow2_clamped(M, 32u, 16384u);
  cublasLtMatmulAlgo_t algo{};
  const float alpha = 1.0f, beta = 0.0f;
  if (pick_best_lt_algo(ctx, LtAlgoKey{kind, mb, N, K}, desc, la, lb, ld, w_bf16, a_bf16, c_ptr,
                        alpha, false, s, algo)) {
    cublasLtMatmul(ctx.handle, desc, &alpha, w_bf16, la, a_bf16, lb, &beta, c_ptr, ld, c_ptr, ld,
                   &algo, ctx.ws, kCublasLtWsBytes, s);
  } else {
    cublasLtMatmul(ctx.handle, desc, &alpha, w_bf16, la, a_bf16, lb, &beta, c_ptr, ld, c_ptr, ld,
                   nullptr, nullptr, 0, s);
  }
  cublasLtMatrixLayoutDestroy(ld);
  cublasLtMatrixLayoutDestroy(lb);
  cublasLtMatrixLayoutDestroy(la);
  cublasLtMatmulDescDestroy(desc);
}

void launch_skinny_nvfp4(const void* a_bf16, const Nvfp4LinearView& w, void* out_bf16,
                         std::uint32_t M, cudaStream_t s) {
  const std::uint32_t grid = (w.N + 15u) / 16u;
  const bool small_k = (w.K <= 768u);
  auto call = [&](auto fn, unsigned int blk) {
    pdl_launch(fn, dim3(grid), dim3(blk), 0, s, static_cast<const __nv_bfloat16*>(a_bf16), M, w.K,
               w.N, w.q, w.s, w.s2, static_cast<__nv_bfloat16*>(out_bf16), w.N,
               static_cast<const unsigned char*>(nullptr),
               static_cast<const unsigned char*>(nullptr), 0.0f,
               static_cast<__nv_bfloat16*>(nullptr), 0u);
  };
  if (small_k) {
    if (M <= 8u) call(skinny_w4a16_fast_k1_t1, 32u);
    else if (M <= 16u) call(skinny_w4a16_fast_k1_t2, 32u);
    else if (M <= 24u) call(skinny_w4a16_fast_k1_t3, 32u);
    else if (M <= 32u) call(skinny_w4a16_fast_k1_w4, 32u);
    else call(skinny_w4a16_fast_k1_w8, 32u);
  } else {
    if (M <= 8u) call(skinny_w4a16_fast_t1, 128u);
    else if (M <= 16u) call(skinny_w4a16_fast_t2, 128u);
    else if (M <= 24u) call(skinny_w4a16_fast_t3, 128u);
    else if (M <= 32u) call(skinny_w4a16_fast_w4, 128u);
    else call(skinny_w4a16_fast_w8, 128u);
  }
}

}  // namespace

void launch_embed_gather(const std::uint32_t* d_tok_ids, const void* embed_w_bf16,
                         void* out_bf16, std::uint32_t num_tokens, std::uint32_t hidden_size,
                         std::uint32_t vocab_size, void* stream) {
  if (num_tokens == 0u) return;
  pdl_launch(embed_gather_kernel, dim3(num_tokens), dim3(256), 0, static_cast<cudaStream_t>(stream),
             d_tok_ids, static_cast<const __nv_bfloat16*>(embed_w_bf16),
             static_cast<__nv_bfloat16*>(out_bf16), num_tokens, hidden_size, vocab_size);
}

void launch_embed_gather_multimodal(const std::uint32_t* d_tok_ids, const void* embed_w_bf16,
                                    const void* mm_feats_bf16, const std::int32_t* d_mm_map,
                                    void* out_bf16, std::uint32_t num_tokens,
                                    std::uint32_t hidden_size, std::uint32_t vocab_size,
                                    void* stream) {
  if (num_tokens == 0u) return;
  pdl_launch(embed_gather_mm_kernel, dim3(num_tokens), dim3(256), 0,
             static_cast<cudaStream_t>(stream), d_tok_ids,
             static_cast<const __nv_bfloat16*>(embed_w_bf16),
             static_cast<const __nv_bfloat16*>(mm_feats_bf16), d_mm_map,
             static_cast<__nv_bfloat16*>(out_bf16), num_tokens, hidden_size, vocab_size);
}

void launch_rms_norm_offset(const void* x_bf16, const void* w_bf16, void* out_bf16,
                            std::uint32_t rows, std::uint32_t dim, float eps, void* stream) {
  if (rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (dim == 2048u) {
    pdl_launch(rms_norm_offset_h2048_kernel<false, false>, dim3(rows), dim3(256), 0, s,
               const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(x_bf16)),
               static_cast<const __nv_bfloat16*>(nullptr),
               static_cast<const __nv_bfloat16*>(w_bf16), static_cast<__nv_bfloat16*>(out_bf16),
               static_cast<std::uint8_t*>(nullptr), static_cast<std::uint8_t*>(nullptr),
               static_cast<std::uint8_t*>(nullptr), rows, eps, 1.0f);
  } else {
    pdl_launch(rms_norm_offset_generic_kernel, dim3(rows), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16),
               static_cast<const __nv_bfloat16*>(w_bf16), static_cast<__nv_bfloat16*>(out_bf16),
               rows, dim, eps);
  }
}

void launch_residual_add_rms_norm_offset(void* hidden_bf16, const void* src_bf16,
                                         const void* w_bf16, void* normed_out_bf16,
                                         std::uint32_t rows, std::uint32_t dim, float eps,
                                         void* stream) {
  if (rows == 0u) return;
  (void)dim;
  pdl_launch(rms_norm_offset_h2048_kernel<true, false>, dim3(rows), dim3(256), 0,
             static_cast<cudaStream_t>(stream), static_cast<__nv_bfloat16*>(hidden_bf16),
             static_cast<const __nv_bfloat16*>(src_bf16),
             static_cast<const __nv_bfloat16*>(w_bf16),
             static_cast<__nv_bfloat16*>(normed_out_bf16), static_cast<std::uint8_t*>(nullptr),
             static_cast<std::uint8_t*>(nullptr), static_cast<std::uint8_t*>(nullptr), rows, eps,
             1.0f);
}

void launch_residual_add_rms_norm_offset_quant_fp4(
    void* hidden_bf16, const void* src_bf16, const void* w_bf16, void* normed_bf16_opt,
    std::uint8_t* q_out, std::uint8_t* sf_swz_out, std::uint32_t rows, std::uint32_t dim,
    float eps, float inv_g_a, void* stream, std::uint8_t* sf_linear_opt) {
  if (rows == 0u) return;
  (void)dim;
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  auto s = static_cast<cudaStream_t>(stream);
  if (src_bf16 != nullptr) {
    pdl_launch(rms_norm_offset_h2048_kernel<true, true>, dim3(m_pad), dim3(256), 0, s,
               static_cast<__nv_bfloat16*>(hidden_bf16),
               static_cast<const __nv_bfloat16*>(src_bf16),
               static_cast<const __nv_bfloat16*>(w_bf16),
               static_cast<__nv_bfloat16*>(normed_bf16_opt), q_out, sf_swz_out, sf_linear_opt,
               rows, eps, inv_g_a);
  } else {
    pdl_launch(rms_norm_offset_h2048_kernel<false, true>, dim3(m_pad), dim3(256), 0, s,
               static_cast<__nv_bfloat16*>(hidden_bf16),
               static_cast<const __nv_bfloat16*>(nullptr),
               static_cast<const __nv_bfloat16*>(w_bf16),
               static_cast<__nv_bfloat16*>(normed_bf16_opt), q_out, sf_swz_out, sf_linear_opt,
               rows, eps, inv_g_a);
  }
}

void launch_quant_fp4_swz_tiled(const void* x_bf16, std::uint8_t* q_out, std::uint8_t* s_swz_out,
                                std::uint32_t rows, std::uint32_t K, float inv_g_a, void* stream) {
  if (rows == 0u) return;
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  dim3 grid((K + 511u) / 512u, m_pad, 1u);
  pdl_launch(quant_fp4_swz_tiled_kernel, grid, dim3(64), 0, static_cast<cudaStream_t>(stream),
             static_cast<const __nv_bfloat16*>(x_bf16), q_out, s_swz_out, rows, K, inv_g_a);
}

void launch_swizzle_nvfp4_scales(const std::uint8_t* src_rowmajor, std::uint8_t* dst_swz,
                                 std::uint32_t rows, std::uint32_t K, void* stream) {
  const std::uint32_t r_pad = (rows + 127u) & ~127u;
  const std::uint32_t k_blks = K >> 4;
  const std::uint32_t k_pad = (k_blks + 3u) & ~3u;
  dim3 grid((k_pad + 255u) / 256u, r_pad, 1u);
  swizzle_nvfp4_scales_kernel<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
      src_rowmajor, dst_swz, rows, k_blks, k_pad);
}

void launch_gdn_gated_rms_silu_quant_fp4(const void* gdn_raw_bf16, const void* z_gate_bf16,
                                         std::uint32_t z_row_stride, const void* norm_w_bf16,
                                         std::uint8_t* q_out, std::uint8_t* sf_swz_out,
                                         std::uint32_t rows, std::uint32_t nv, std::uint32_t hd,
                                         float eps, float inv_g_a, void* stream) {
  if (rows == 0u) return;
  (void)nv;
  (void)hd;
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  pdl_launch(gdn_gated_rms_silu_quant_fp4_d128_h32_kernel, dim3(m_pad), dim3(256), 0,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(gdn_raw_bf16),
             static_cast<const __nv_bfloat16*>(z_gate_bf16), z_row_stride,
             static_cast<const __nv_bfloat16*>(norm_w_bf16), q_out, sf_swz_out, rows, eps, inv_g_a);
}

void launch_gdn_gated_rms_silu_bf16(const void* gdn_raw_bf16, const void* z_gate_bf16,
                                    std::uint32_t z_row_stride, const void* norm_w_bf16,
                                    void* out_bf16, std::uint32_t rows, std::uint32_t nv,
                                    std::uint32_t hd, float eps, void* stream) {
  if (rows == 0u) return;
  const std::uint32_t total_heads = rows * nv;
  pdl_launch(gdn_gated_rms_silu_bf16_kernel, dim3(total_heads), dim3(hd), 0,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(gdn_raw_bf16),
             static_cast<const __nv_bfloat16*>(z_gate_bf16), z_row_stride,
             static_cast<const __nv_bfloat16*>(norm_w_bf16), static_cast<__nv_bfloat16*>(out_bf16),
             rows, nv, hd, eps);
}

void launch_sigmoid_gate_mul_quant_fp4(const void* attn_bf16, const void* gate_bf16,
                                       std::uint8_t* q_out, std::uint8_t* sf_swz_out,
                                       std::uint32_t rows, std::uint32_t dim, float inv_g_a,
                                       void* stream) {
  if (rows == 0u) return;
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  dim3 grid((dim + 511u) / 512u, m_pad, 1u);
  pdl_launch(sigmoid_gate_mul_quant_fp4_tiled_kernel, grid, dim3(64), 0,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(attn_bf16),
             static_cast<const __nv_bfloat16*>(gate_bf16), q_out, sf_swz_out, rows, dim, inv_g_a);
}

void launch_sigmoid_gate_mul_bf16(const void* attn_bf16, const void* gate_bf16, void* out_bf16,
                                  std::uint32_t total_elems, void* stream) {
  if (total_elems == 0u) return;
  const std::uint32_t nvec8 = total_elems >> 3;
  pdl_launch(sigmoid_gate_mul_vec8_kernel, dim3((nvec8 + 255u) / 256u), dim3(256), 0,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(attn_bf16),
             static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<__nv_bfloat16*>(out_bf16),
             nvec8);
}

void launch_silu_mul_quant_fp4(const void* gate_bf16, const void* up_bf16, std::uint8_t* q_out,
                               std::uint8_t* sf_swz_out, std::uint32_t rows, std::uint32_t I,
                               float inv_g_a, void* stream) {
  if (rows == 0u) return;
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  dim3 grid((I + 511u) / 512u, m_pad, 1u);
  pdl_launch(silu_mul_quant_fp4_tiled_kernel, grid, dim3(64), 0, static_cast<cudaStream_t>(stream),
             static_cast<const __nv_bfloat16*>(gate_bf16),
             static_cast<const __nv_bfloat16*>(up_bf16), q_out, sf_swz_out, rows, I, inv_g_a);
}

void launch_silu_mul_packed_quant_fp4(const void* gate_up_bf16, std::uint8_t* q_out,
                                      std::uint8_t* sf_swz_out, std::uint32_t rows,
                                      std::uint32_t I, float scale_g, float scale_u, float inv_g_a,
                                      void* stream) {
  if (rows == 0u) return;
  const std::uint32_t m_pad = (rows + 127u) & ~127u;
  dim3 grid((I + 511u) / 512u, m_pad, 1u);
  pdl_launch(silu_mul_packed_quant_fp4_tiled_kernel, grid, dim3(64), 0,
             static_cast<cudaStream_t>(stream), static_cast<const __nv_bfloat16*>(gate_up_bf16),
             q_out, sf_swz_out, rows, I, scale_g, scale_u, inv_g_a);
}

bool launch_cublaslt_nvfp4_gemm(const std::uint8_t* act_fp4, const std::uint8_t* act_sf_swz,
                                const std::uint8_t* w_fp4, const std::uint8_t* w_sf_swz,
                                float alpha, void* out_bf16, std::uint32_t M, std::uint32_t N,
                                std::uint32_t K, void* stream) {
  auto& ctx = lt_ctx();
  if (!ctx.ensure_init() || M == 0u || N == 0u || K == 0u || (N % 16u) != 0u || (K % 32u) != 0u) {
    return false;
  }
  // CUDA_R_4F_E2M1 requires M to be a multiple of 16; all activation/output chunk buffers are
  // allocated in multiples of 128 rows and padded scale rows are zero-filled by quantizers.
  const std::uint32_t M_lt = (M + 15u) & ~15u;
  auto s = static_cast<cudaStream_t>(stream);
  const LtPlanKey pkey{0u, M_lt, N, K};
  const float beta = 0.0f;

  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (auto& pl : ctx.plans) {
      if (pl.key == pkey) {
        (void)cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf_swz,
                                             sizeof(w_sf_swz));
        (void)cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                             &act_sf_swz, sizeof(act_sf_swz));
        return cublasLtMatmul(ctx.handle, pl.desc, &alpha, w_fp4, pl.la, act_fp4, pl.lb, &beta,
                              out_bf16, pl.ld, out_bf16, pl.ld, &pl.algo, ctx.ws, kCublasLtWsBytes,
                              s) == CUBLAS_STATUS_SUCCESS;
      }
    }
  }

  LtPlan pl{};
  pl.key = pkey;
  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  auto destroy_pl = [&]() {
    if (pl.ld) cublasLtMatrixLayoutDestroy(pl.ld);
    if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
    if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
    if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
  };
  if (cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode,
                                     sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode,
                                     sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf_swz,
                                     sizeof(w_sf_swz)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_sf_swz,
                                     sizeof(act_sf_swz)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_4F_E2M1, K, N, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_4F_E2M1, K, M_lt, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.ld, CUDA_R_16BF, N, M_lt, N) != CUBLAS_STATUS_SUCCESS) {
    destroy_pl();
    return false;
  }
  const std::uint32_t mb = next_pow2_clamped(M_lt, 64u, 16384u);
  if (!pick_best_lt_algo(ctx, LtAlgoKey{0u, mb, N, K}, pl.desc, pl.la, pl.lb, pl.ld, w_fp4, act_fp4,
                         out_bf16, alpha, true, s, pl.algo)) {
    destroy_pl();
    return false;
  }
  const bool ok =
      (cublasLtMatmul(ctx.handle, pl.desc, &alpha, w_fp4, pl.la, act_fp4, pl.lb, &beta, out_bf16,
                      pl.ld, out_bf16, pl.ld, &pl.algo, ctx.ws, kCublasLtWsBytes, s) ==
       CUBLAS_STATUS_SUCCESS);
  if (ok) {
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (ctx.plans.size() >= 128u) ctx.clear_plans();
    ctx.plans.push_back(pl);
  } else {
    destroy_pl();
  }
  return ok;
}

// Dedicated coalesced wave-balanced M=1 W4A16 NVFP4 GEMV (`K % 1024 == 0`, `K <= 4096`).
// Eliminates MMA zero-padding and 48-SM wave tails on `gdn_qkv`, `gdn_o`, `attn_qkv`, `attn_o`!
__device__ __forceinline__ float2 p_e2m1x2_raw(unsigned int b) {
  const unsigned int lo = ((b & 8u) << 12) | ((b & 7u) << 9);
  const unsigned int hi = ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
  const unsigned int raw = lo | hi;
  return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

__device__ __forceinline__ uint4 p_ld_ca16(const void* p) {
  uint4 v;
  asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float p_dot32_nvfp4(uint4 w, unsigned short sc16,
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
      const float2 wf = p_e2m1x2_raw((w0 >> (8 * i)) & 0xFFu);
      const float2 af = __bfloat1622float2(ab0[i]);
      s = fmaf(wf.x, af.x, fmaf(wf.y, af.y, s));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 wf = p_e2m1x2_raw((w1 >> (8 * i)) & 0xFFu);
      const float2 af = __bfloat1622float2(ab1[i]);
      s = fmaf(wf.x, af.x, fmaf(wf.y, af.y, s));
    }
    return s;
  };
  return dot16(w.x, w.y, s_a_ptr) * sc.x + dot16(w.z, w.w, s_a_ptr + 16) * sc.y;
}

__global__ void __launch_bounds__(128, 4) w4a16_gemv_k1_kernel(
    const __nv_bfloat16* __restrict__ A, const unsigned char* __restrict__ W,
    const unsigned char* __restrict__ S, float s2_scaled, __nv_bfloat16* __restrict__ C,
    std::uint32_t N, std::uint32_t K) {
  atlas_pdl_enter();
  __shared__ __align__(16) __nv_bfloat16 s_a[4096];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  const auto* a4 = reinterpret_cast<const uint4*>(A);
  auto* sa4 = reinterpret_cast<uint4*>(s_a);
  const std::uint32_t n_u4 = K >> 3;
  for (std::uint32_t i = tid; i < n_u4; i += 128u) sa4[i] = __ldg(&a4[i]);
  __syncthreads();

  // Exact balanced row partition across gridDim.x CTAs (multiple of 48 SMs -> 0 wave tail!)
  const std::uint32_t base = N / gridDim.x;
  const std::uint32_t rem = N % gridDim.x;
  const std::uint32_t r_start = blockIdx.x * base + min(blockIdx.x, rem);
  const std::uint32_t r_end = r_start + base + (blockIdx.x < rem ? 1u : 0u);

  const std::uint32_t n_chunks = K >> 10;  // 1024 K-elems = 512B coalesced per warp!
  const std::size_t row_q_bytes = K >> 1;
  const std::size_t row_s_shorts = K >> 5;
  const auto* S16 = reinterpret_cast<const unsigned short*>(S);

  const std::uint32_t first_r = r_start + warp;
  if (first_r >= r_end) return;

  uint4 cur_w = p_ld_ca16(W + static_cast<std::size_t>(first_r) * row_q_bytes + lane * 16u);
  unsigned short cur_sc = __ldg(S16 + static_cast<std::size_t>(first_r) * row_s_shorts + lane);

  for (std::uint32_t r = first_r; r < r_end; r += 4u) {
    const std::size_t rq = static_cast<std::size_t>(r) * row_q_bytes;
    const std::size_t rs = static_cast<std::size_t>(r) * row_s_shorts;
    const std::uint32_t next_r = r + 4u;
    float sum = 0.0f;

    for (std::uint32_t c = 0u; c < n_chunks; ++c) {
      uint4 nxt_w{};
      unsigned short nxt_sc = 0u;
      if (c + 1u < n_chunks) {
        nxt_w = p_ld_ca16(W + rq + (c + 1u) * 512u + lane * 16u);
        nxt_sc = __ldg(S16 + rs + (c + 1u) * 32u + lane);
      } else if (next_r < r_end) {
        nxt_w = p_ld_ca16(W + static_cast<std::size_t>(next_r) * row_q_bytes + lane * 16u);
        nxt_sc = __ldg(S16 + static_cast<std::size_t>(next_r) * row_s_shorts + lane);
      }
      sum += p_dot32_nvfp4(cur_w, cur_sc, s_a + c * 1024u + lane * 32u);
      cur_w = nxt_w;
      cur_sc = nxt_sc;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0u) {
      C[r] = __float2bfloat16_rn(sum * s2_scaled);
    }
  }
}

void launch_dense_linear(const void* a_bf16, const std::uint8_t* a_fp4_opt,
                         const std::uint8_t* a_sf_swz_opt, float a_g_scale,
                         const Nvfp4LinearView& w, void* out_bf16, std::uint32_t M,
                         std::uint8_t* scratch_fp4, std::uint8_t* scratch_sf_swz, void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (w.q != nullptr) {
    static const bool allow_dense_k1 = []() {
      const char* e = std::getenv("GLITTER_MINICPMO_DENSE_K1");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    if (allow_dense_k1 && M == 1u && a_bf16 != nullptr && w.K == 4096u && w.N >= 512u &&
        w.N <= 4096u) {
      // High-MLP 512-CTA coalesced W4A16 GEMV eliminates skinny_mma's 128-CTA wave tail on gdn_o/attn_o!
      const std::uint32_t grid = (w.N + 3u) / 4u;
      pdl_launch(w4a16_gemv_k1_kernel, dim3(grid), dim3(128u), 0, s,
                 static_cast<const __nv_bfloat16*>(a_bf16), w.q, w.s, w.s2 * 16384.0f,
                 static_cast<__nv_bfloat16*>(out_bf16), w.N, w.K);
      return;
    }
    if ((M <= 32u && a_bf16 != nullptr) || w.s_swz == nullptr) {
      // Wave 5E-9 zero-spill skinny_w4a16_fast (~238 GB/s on GB10!)
      for (std::uint32_t r0 = 0u; r0 < M; r0 += 64u) {
        const std::uint32_t chunk = std::min(64u, M - r0);
        const auto* a_ptr = static_cast<const __nv_bfloat16*>(a_bf16) +
                            static_cast<std::size_t>(r0) * w.K;
        auto* c_ptr = static_cast<__nv_bfloat16*>(out_bf16) + static_cast<std::size_t>(r0) * w.N;
        launch_skinny_nvfp4(a_ptr, w, c_ptr, chunk, s);
      }
      return;
    }
    const std::uint8_t* aq = a_fp4_opt;
    const std::uint8_t* asf = a_sf_swz_opt;
    float ga = a_g_scale;
    if (aq == nullptr || asf == nullptr) {
      ga = 1.0f;
      launch_quant_fp4_swz_tiled(a_bf16, scratch_fp4, scratch_sf_swz, M, w.K, 1.0f, stream);
      aq = scratch_fp4;
      asf = scratch_sf_swz;
    }
    if (launch_cublaslt_nvfp4_gemm(aq, asf, w.q, w.s_swz, w.s2 * ga, out_bf16, M, w.N, w.K,
                                   stream)) {
      return;
    }
    if (a_bf16 == nullptr) {
      std::fprintf(stderr,
                   "[glitter-minicpmo] ERROR: cuBLASLt NVFP4 GEMM failed (M=%u N=%u K=%u) with no BF16 fallback\n",
                   M, w.N, w.K);
      return;
    }
    for (std::uint32_t r0 = 0u; r0 < M; r0 += 64u) {
      const std::uint32_t chunk = std::min(64u, M - r0);
      const auto* a_ptr = static_cast<const __nv_bfloat16*>(a_bf16) +
                          static_cast<std::size_t>(r0) * w.K;
      auto* c_ptr = static_cast<__nv_bfloat16*>(out_bf16) + static_cast<std::size_t>(r0) * w.N;
      launch_skinny_nvfp4(a_ptr, w, c_ptr, chunk, s);
    }
    return;
  }
  launch_bf16_linear(a_bf16, w.bf16, out_bf16, M, w.N, w.K, stream);
}

void launch_nvfp4_swiglu_decode(const void* a_bf16, const Nvfp4LinearView& gate_w,
                                const Nvfp4LinearView& up_w, void* out_bf16, std::uint32_t M,
                                void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t grid = (gate_w.N + 7u) / 8u;
  auto call = [&](auto fn) {
    pdl_launch(fn, dim3(grid), dim3(128), 0, s, static_cast<const __nv_bfloat16*>(a_bf16), M,
               gate_w.K, gate_w.N, gate_w.q, gate_w.s, gate_w.s2,
               static_cast<__nv_bfloat16*>(out_bf16), gate_w.N, up_w.q, up_w.s, up_w.s2,
               static_cast<__nv_bfloat16*>(out_bf16), up_w.N);
  };
  if (M <= 8u) call(skinny_w4a16_swiglu_fast_t1);
  else if (M <= 16u) call(skinny_w4a16_swiglu_fast_t2);
  else if (M <= 24u) call(skinny_w4a16_swiglu_fast_t3);
  else if (M <= 32u) call(skinny_w4a16_swiglu_fast_w4);
  else call(skinny_w4a16_swiglu_fast_w8);
}

void launch_bf16_linear(const void* a_bf16, const void* w_bf16, void* c_bf16, std::uint32_t M,
                        std::uint32_t N, std::uint32_t K, void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (M <= 32u && (K % 256u) == 0u) {
    if (N <= 512u) {
      pdl_launch(bf16_gemv_m32_bn8, dim3((N + 7u) / 8u), dim3(128), 0, s,
                 static_cast<const __nv_bfloat16*>(a_bf16),
                 static_cast<const unsigned char*>(w_bf16), static_cast<__nv_bfloat16*>(c_bf16),
                 static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), static_cast<int>(N),
                 0);
    } else {
      pdl_launch(bf16_gemv_m32, dim3((N + 15u) / 16u), dim3(128), 0, s,
                 static_cast<const __nv_bfloat16*>(a_bf16),
                 static_cast<const unsigned char*>(w_bf16), static_cast<__nv_bfloat16*>(c_bf16),
                 static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), static_cast<int>(N),
                 0);
    }
    return;
  }
  cublaslt_bf16_gemm(a_bf16, w_bf16, c_bf16, CUDA_R_16BF, M, N, K, s);
}

// Saturated 64-CTA BF16 -> FP32 Multi-Row Router GEMV (`M <= 16, N <= 512, K = 2048`):
// 4 experts/CTA (1 warp/expert), keeps all 48 GB10 SMs busy during DSpark verify too!
__global__ void __launch_bounds__(128, 4) bf16_gemv_m16_router_f32_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ C, std::uint32_t M, std::uint32_t N, std::uint32_t K) {
  atlas_pdl_enter();
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t e = blockIdx.x * 4u + warp;
  if (e >= N) return;

  const auto* w4 = reinterpret_cast<const uint4*>(W + static_cast<std::size_t>(e) * K);
  const auto* a4 = reinterpret_cast<const uint4*>(A);
  const std::uint32_t n_u4 = K >> 3;  // 256 for K=2048

  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  uint4 cur_w;
  asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(cur_w.x), "=r"(cur_w.y), "=r"(cur_w.z), "=r"(cur_w.w)
               : "l"(w4 + lane));

  for (std::uint32_t i = lane; i < n_u4; i += 32u) {
    uint4 nxt_w{};
    if (i + 32u < n_u4) {
      asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(nxt_w.x), "=r"(nxt_w.y), "=r"(nxt_w.z), "=r"(nxt_w.w)
                   : "l"(w4 + i + 32u));
    }
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&cur_w);
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(wb[j]);
      wf[2 * j] = f.x;
      wf[2 * j + 1] = f.y;
    }
    for (std::uint32_t m = 0u; m < M; ++m) {
      const uint4 av = __ldg(&a4[static_cast<std::size_t>(m) * n_u4 + i]);
      const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
      float s = acc[m];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 af = __bfloat1622float2(ab[j]);
        s = fmaf(wf[2 * j], af.x, fmaf(wf[2 * j + 1], af.y, s));
      }
      acc[m] = s;
    }
    cur_w = nxt_w;
  }

  for (std::uint32_t m = 0u; m < M; ++m) {
    float s = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0u) C[static_cast<std::size_t>(m) * N + e] = s;
  }
}

void launch_bf16_linear_f32(const void* a_bf16, const void* w_bf16, float* c_f32, std::uint32_t M,
                            std::uint32_t N, std::uint32_t K, void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  if (M <= 16u && K == 2048u && N <= 512u && N >= 8u) {
    pdl_launch(bf16_gemv_m16_router_f32_kernel, dim3((N + 3u) / 4u), dim3(128u), 0, s,
               static_cast<const __nv_bfloat16*>(a_bf16),
               static_cast<const __nv_bfloat16*>(w_bf16), c_f32, M, N, K);
    return;
  }
  if (M <= 32u && (K % 256u) == 0u && N <= 512u && N >= 8u) {
    pdl_launch(bf16_gemv_m32_bn8_f32, dim3((N + 7u) / 8u), dim3(128u), 0, s,
               static_cast<const __nv_bfloat16*>(a_bf16),
               static_cast<const unsigned char*>(w_bf16), c_f32, static_cast<int>(M),
               static_cast<int>(N), static_cast<int>(K), static_cast<int>(N));
    return;
  }
  if (M <= 16u && (K & 7u) == 0u) {
    pdl_launch(bf16_gemv_f32_multirow_kernel, dim3((N + 3u) / 4u), dim3(128), 0, s,
               static_cast<const __nv_bfloat16*>(a_bf16),
               static_cast<const __nv_bfloat16*>(w_bf16), c_f32, M, N, K);
    return;
  }
  cublaslt_bf16_gemm(a_bf16, w_bf16, c_f32, CUDA_R_32F, M, N, K, s);
}

void launch_fp8_linear(const void* a_bf16, const std::uint8_t* w_fp8, const float* row_scales,
                       void* out_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                       void* stream) {
  if (M == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const auto* rs_u8 = reinterpret_cast<const unsigned char*>(row_scales);
  for (std::uint32_t r0 = 0u; r0 < M; r0 += 32u) {
    const std::uint32_t chunk = std::min(32u, M - r0);
    const auto* a_ptr =
        static_cast<const __nv_bfloat16*>(a_bf16) + static_cast<std::size_t>(r0) * K;
    auto* c_ptr = static_cast<__nv_bfloat16*>(out_bf16) + static_cast<std::size_t>(r0) * N;
    if (chunk <= 16u) {
      pdl_launch(fp8_gemv_m16, dim3((N + 15u) / 16u), dim3(128), 0, s, a_ptr, w_fp8, rs_u8, c_ptr,
                 static_cast<int>(chunk), static_cast<int>(N), static_cast<int>(K));
    } else {
      pdl_launch(fp8_gemv_m32, dim3((N + 15u) / 16u), dim3(128), 0, s, a_ptr, w_fp8, rs_u8, c_ptr,
                 static_cast<int>(chunk), static_cast<int>(N), static_cast<int>(K));
    }
  }
}

void launch_lm_head_q2_build(const void* w_ptr, const float* row_scales_opt, bool is_fp8,
                             std::uint32_t* codes_out, void* scales_h2_out, std::uint32_t N,
                             std::uint32_t K, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const dim3 grid((N + 15u) / 16u, K >> 6, 1u);  // Group-64 scales (2x smaller scale traffic!)
  if (is_fp8) {
    lm_head_q2_quantize_fp8<<<grid, dim3(32), 0, s>>>(
        static_cast<const unsigned char*>(w_ptr), row_scales_opt, codes_out,
        static_cast<__half2*>(scales_h2_out), N, K);
  } else {
    lm_head_q2_quantize<<<grid, dim3(32), 0, s>>>(static_cast<const __nv_bfloat16*>(w_ptr),
                                                  codes_out, static_cast<__half2*>(scales_h2_out),
                                                  N, K);
  }
}

void launch_lm_head_q2_exact(const void* x_bf16, const std::uint32_t* codes, const void* scales_h2,
                             const void* exact_w, const float* exact_row_scales_opt,
                             bool exact_is_fp8, void* out_bf16, int* row_max_buf,
                             std::uint32_t* cand_count_buf, std::uint32_t* cand_ids_buf,
                             std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                             std::uint32_t pitch, void* stream) {
  if (rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t ntiles = (N + 15u) >> 4;
  pdl_launch(lm_head_q2_init, dim3(1), dim3(64), 0, s, row_max_buf, cand_count_buf, rows);
  if (rows <= 16u) {
    pdl_launch(lm_head_q2_screen, dim3((ntiles + 7u) >> 3), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16), codes,
               static_cast<const __half2*>(scales_h2), static_cast<__nv_bfloat16*>(out_bf16),
               row_max_buf, rows, N, K, pitch);
  } else {
    pdl_launch(lm_head_q2_screen_m32, dim3((ntiles + 7u) >> 3), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16), codes,
               static_cast<const __half2*>(scales_h2), static_cast<__nv_bfloat16*>(out_bf16),
               row_max_buf, rows, N, K, pitch);
  }
  pdl_launch(lm_head_q2_filter, dim3((N + 2047u) >> 11, rows, 1u), dim3(256), 0, s,
             static_cast<const __nv_bfloat16*>(out_bf16), row_max_buf, cand_count_buf, cand_ids_buf,
             N, pitch);
  if (exact_is_fp8) {
    pdl_launch(lm_head_q2_refine_fp8, dim3(64u, rows, 1u), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16),
               static_cast<const unsigned char*>(exact_w), exact_row_scales_opt, cand_count_buf,
               cand_ids_buf, static_cast<__nv_bfloat16*>(out_bf16), K, pitch);
  } else {
    pdl_launch(lm_head_q2_refine_bf16, dim3(64u, rows, 1u), dim3(256), 0, s,
               static_cast<const __nv_bfloat16*>(x_bf16),
               static_cast<const __nv_bfloat16*>(exact_w), cand_count_buf, cand_ids_buf,
               static_cast<__nv_bfloat16*>(out_bf16), K, pitch);
  }
}

void launch_gpu_topk_multi_devsuppress(const void* logits_bf16, TopKEntry* block_scratch,
                                       TopKEntry* topk_out, std::uint32_t num_rows,
                                       std::uint32_t vocab_size, std::uint32_t k,
                                       const std::uint32_t* d_suppress_tok, void* stream,
                                       bool per_row_suppress) {
  if (num_rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  pdl_launch(topk_fast_init_kernel, dim3(1u), dim3(64u), 0, s, block_scratch, num_rows);
  pdl_launch(topk_fast_max_kernel, dim3(kTopKFastCtas, num_rows, 1u), dim3(256u), 0, s,
             static_cast<const __nv_bfloat16*>(logits_bf16), block_scratch, num_rows, vocab_size,
             d_suppress_tok, per_row_suppress);
  pdl_launch(topk_fast_collect_kernel, dim3(kTopKFastCtas, num_rows, 1u), dim3(256u), 0, s,
             static_cast<const __nv_bfloat16*>(logits_bf16), block_scratch, num_rows, vocab_size,
             d_suppress_tok, per_row_suppress);
  pdl_launch(topk_fast_sort_kernel, dim3(num_rows), dim3(256u), 0, s, block_scratch, topk_out,
             num_rows, k);
}

void prepare_cublaslt_nvfp4_shapes(const std::pair<std::uint32_t, std::uint32_t>* nk_shapes,
                                   std::size_t num_shapes, std::uint32_t ref_m, void* stream) {
  if (num_shapes == 0u || ref_m == 0u) return;
  std::uint32_t max_n = 0u, max_k = 0u;
  for (std::size_t i = 0; i < num_shapes; ++i) {
    max_n = std::max(max_n, nk_shapes[i].first);
    max_k = std::max(max_k, nk_shapes[i].second);
  }
  const std::uint32_t top_b = next_pow2_clamped(ref_m, 64u, 16384u);
  std::vector<std::uint32_t> buckets;
  for (std::uint32_t b = 128u; b <= top_b; b <<= 1) buckets.push_back(b);
  if (buckets.empty() || buckets.back() != top_b) buckets.push_back(top_b);

  std::uint8_t *d_aq = nullptr, *d_asf = nullptr, *d_wq = nullptr, *d_wsf = nullptr;
  void* d_out = nullptr;
  const std::size_t aq_b = static_cast<std::size_t>(top_b) * (max_k >> 1);
  const std::size_t asf_b = nvfp4_swz_scale_bytes(top_b, max_k);
  const std::size_t wq_b = static_cast<std::size_t>(max_n) * (max_k >> 1);
  const std::size_t wsf_b = nvfp4_swz_scale_bytes(max_n, max_k);
  const std::size_t out_b = static_cast<std::size_t>(top_b) * max_n * 2u;
  if (cudaMalloc(&d_aq, aq_b) == cudaSuccess && cudaMalloc(&d_asf, asf_b) == cudaSuccess &&
      cudaMalloc(&d_wq, wq_b) == cudaSuccess && cudaMalloc(&d_wsf, wsf_b) == cudaSuccess &&
      cudaMalloc(&d_out, out_b) == cudaSuccess) {
    auto s = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(d_aq, 0, aq_b, s);
    cudaMemsetAsync(d_asf, 0, asf_b, s);
    cudaMemsetAsync(d_wq, 0, wq_b, s);
    cudaMemsetAsync(d_wsf, 0, wsf_b, s);
    for (std::size_t i = 0; i < num_shapes; ++i) {
      for (std::uint32_t mb : buckets) {
        (void)launch_cublaslt_nvfp4_gemm(d_aq, d_asf, d_wq, d_wsf, 1.0f, d_out, mb,
                                         nk_shapes[i].first, nk_shapes[i].second, stream);
      }
    }
    cudaStreamSynchronize(s);
  }
  if (d_out) cudaFree(d_out);
  if (d_wsf) cudaFree(d_wsf);
  if (d_wq) cudaFree(d_wq);
  if (d_asf) cudaFree(d_asf);
  if (d_aq) cudaFree(d_aq);
}

void prepare_cublaslt_bf16_f32_shapes(const std::pair<std::uint32_t, std::uint32_t>* nk_shapes,
                                      std::size_t num_shapes, std::uint32_t ref_m, void* stream) {
  if (num_shapes == 0u || ref_m == 0u) return;
  std::uint32_t max_n = 0u, max_k = 0u;
  for (std::size_t i = 0; i < num_shapes; ++i) {
    max_n = std::max(max_n, nk_shapes[i].first);
    max_k = std::max(max_k, nk_shapes[i].second);
  }
  const std::uint32_t top_b = next_pow2_clamped(ref_m, 64u, 16384u);
  std::vector<std::uint32_t> buckets;
  for (std::uint32_t b = 64u; b <= top_b; b <<= 1) buckets.push_back(b);
  if (buckets.empty() || buckets.back() != top_b) buckets.push_back(top_b);

  void *d_a = nullptr, *d_w = nullptr, *d_c = nullptr;
  const std::size_t a_b = static_cast<std::size_t>(top_b) * max_k * 2u;
  const std::size_t w_b = static_cast<std::size_t>(max_n) * max_k * 2u;
  const std::size_t c_b = static_cast<std::size_t>(top_b) * max_n * 4u;
  if (cudaMalloc(&d_a, a_b) == cudaSuccess && cudaMalloc(&d_w, w_b) == cudaSuccess &&
      cudaMalloc(&d_c, c_b) == cudaSuccess) {
    auto s = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(d_a, 0, a_b, s);
    cudaMemsetAsync(d_w, 0, w_b, s);
    for (std::size_t i = 0; i < num_shapes; ++i) {
      for (std::uint32_t mb : buckets) {
        cublaslt_bf16_gemm(d_a, d_w, d_c, CUDA_R_32F, mb, nk_shapes[i].first, nk_shapes[i].second,
                           s);
      }
    }
    cudaStreamSynchronize(s);
  }
  if (d_c) cudaFree(d_c);
  if (d_w) cudaFree(d_w);
  if (d_a) cudaFree(d_a);
}

}  // namespace glitter::minicpmo
