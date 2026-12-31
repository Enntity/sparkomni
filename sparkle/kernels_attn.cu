// SPDX-License-Identifier: Apache-2.0
#include "kernels_minicpmo.hpp"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "kernels/minicpmo_attn_fp8.cu"

namespace glitter::minicpmo {
namespace {

void ensure_block_select_smem_attr() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(minicpmo_attn_block_select_64,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(BlockSelectSmem) + 1024u));
  });
}

__constant__ float c_mrope_inv_freq[64];

void ensure_mrope_inv_freq(std::uint32_t rotary_dim, float theta) {
  static std::mutex mu;
  static std::uint32_t cached_dim = 0u;
  static float cached_theta = 0.0f;
  std::lock_guard<std::mutex> lk(mu);
  if (cached_dim == rotary_dim && cached_theta == theta) return;
  float h_freq[64]{};
  const std::uint32_t half = std::min<std::uint32_t>(rotary_dim >> 1, 64u);
  for (std::uint32_t i = 0u; i < half; ++i) {
    const double exp_d = static_cast<double>(2u * i) / static_cast<double>(rotary_dim);
    h_freq[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), exp_d));
  }
  (void)cudaMemcpyToSymbol(c_mrope_inv_freq, h_freq, sizeof(h_freq));
  cached_dim = rotary_dim;
  cached_theta = theta;
}

// Fused QKV-gate split + Qwen3.5 offset-from-1 Q/K RMSNorm + partial interleaved canvas MRoPE
// (`rotary_dim=64`, `mrope_section=[11,11,10]`, `lane % 3` -> T/H/W) + linear BF16 KV cache write!
// 4 warps (128 threads) per CTA: each warp owns 1 head of 1 token (lane 0..31 -> uint4 = 8 BF16).
// Grid: (ceil((nq + nkv) / 4), num_tokens, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) attn_qkv_norm_mrope_cache_d256_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [M, nq*512 + 2*nkv*256]
    const __nv_bfloat16* __restrict__ q_norm_w,  // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [256]
    const std::uint32_t* __restrict__ pos_t,     // [M] or nullptr
    const std::uint32_t* __restrict__ pos_h,     // [M] or nullptr
    const std::uint32_t* __restrict__ pos_w,     // [M] or nullptr
    std::uint32_t start_pos,
    const std::uint32_t* __restrict__ d_step_pos,  // [0]=kv_pos0, [1]=rope_pos0 (optional)
    __nv_bfloat16* __restrict__ q_out,             // [M, nq, 256]
    __nv_bfloat16* __restrict__ gate_out,          // [M, nq, 256]
    __nv_bfloat16* __restrict__ k_cache,           // [max_ctx, nkv, 256]
    __nv_bfloat16* __restrict__ v_cache,           // [max_ctx, nkv, 256]
    unsigned char* __restrict__ k_fp8_opt,         // [nkv, stride_blks*4, 256] or nullptr
    unsigned int* __restrict__ v_fp8_opt,          // [nkv, stride_blks, 256] or nullptr
    float* __restrict__ k_scale_opt,               // [nkv, stride_blks*4] or nullptr
    float* __restrict__ v_scale_opt,               // [nkv, stride_blks*4] or nullptr
    std::uint32_t fp8_stride_blks,
    std::uint32_t num_tokens, std::uint32_t nq, std::uint32_t nkv, std::uint32_t rotary_dim,
    float eps) {
  atlas_pdl_enter();
  const std::uint32_t tok = blockIdx.y;
  if (tok >= num_tokens) return;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t h_idx = blockIdx.x * 4u + warp;
  if (h_idx >= nq + nkv) return;

  constexpr std::uint32_t HD = 256u;
  const std::uint32_t qg_elems = nq * 2u * HD;
  const std::uint32_t kv_elems = nkv * HD;
  const std::uint32_t total_stride = qg_elems + 2u * kv_elems;
  const __nv_bfloat16* row = qkv + static_cast<std::size_t>(tok) * total_stride;

  const std::uint32_t kv_pos = (d_step_pos != nullptr ? d_step_pos[0] : start_pos) + tok;
  const std::uint32_t rope_base = (d_step_pos != nullptr ? d_step_pos[1] : start_pos) + tok;

  __shared__ float sm[4][256];

  const bool is_q = (h_idx < nq);
  const __nv_bfloat16* src_x = nullptr;
  const __nv_bfloat16* norm_w = nullptr;
  __nv_bfloat16* dst_x = nullptr;
  std::uint32_t kvh_cur = 0u;

  if (is_q) {
    src_x = row + static_cast<std::size_t>(h_idx) * (2u * HD);
    const __nv_bfloat16* src_gate = src_x + HD;
    __nv_bfloat16* dst_gate = gate_out + (static_cast<std::size_t>(tok) * nq + h_idx) * HD;
    reinterpret_cast<uint4*>(dst_gate)[lane] = reinterpret_cast<const uint4*>(src_gate)[lane];
    norm_w = q_norm_w;
    dst_x = q_out + (static_cast<std::size_t>(tok) * nq + h_idx) * HD;
  } else {
    const std::uint32_t kvh = h_idx - nq;
    kvh_cur = kvh;
    const std::size_t cache_off =
        static_cast<std::size_t>(kv_pos) * kv_elems + static_cast<std::size_t>(kvh) * HD;
    const __nv_bfloat16* src_v = row + qg_elems + kv_elems + static_cast<std::size_t>(kvh) * HD;
    const uint4 vv = reinterpret_cast<const uint4*>(src_v)[lane];
    reinterpret_cast<uint4*>(v_cache + cache_off)[lane] = vv;

    // Optional inline FP8 shadow write for V (zero extra kernel launch during decode/verify!)
    if (v_fp8_opt != nullptr && v_scale_opt != nullptr) {
      float vf[8];
      vf[0] = __uint_as_float(vv.x << 16);
      vf[1] = __uint_as_float(vv.x & 0xFFFF0000u);
      vf[2] = __uint_as_float(vv.y << 16);
      vf[3] = __uint_as_float(vv.y & 0xFFFF0000u);
      vf[4] = __uint_as_float(vv.z << 16);
      vf[5] = __uint_as_float(vv.z & 0xFFFF0000u);
      vf[6] = __uint_as_float(vv.w << 16);
      vf[7] = __uint_as_float(vv.w & 0xFFFF0000u);
      float av = fmaxf(
          fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))),
          fmaxf(fmaxf(fabsf(vf[4]), fabsf(vf[5])), fmaxf(fabsf(vf[6]), fabsf(vf[7]))));
      av = minicpmo_attn::warp_max(av);
      const float vs = av * (1.0f / 448.0f);
      const float inv_vs = (av > 0.0f) ? (448.0f / av) : 0.0f;
      const unsigned int pv0 = minicpmo_attn::pack4_e4m3(vf[0] * inv_vs, vf[1] * inv_vs,
                                                         vf[2] * inv_vs, vf[3] * inv_vs);
      const unsigned int pv1 = minicpmo_attn::pack4_e4m3(vf[4] * inv_vs, vf[5] * inv_vs,
                                                         vf[6] * inv_vs, vf[7] * inv_vs);
      const std::size_t total_pad = static_cast<std::size_t>(fp8_stride_blks) * 4u;
      if (lane == 0u) v_scale_opt[static_cast<std::size_t>(kvh) * total_pad + kv_pos] = vs;
      const std::size_t blk = kv_pos >> 2;
      const std::uint32_t sub = kv_pos & 3u;
      unsigned char* v_bytes = reinterpret_cast<unsigned char*>(
          v_fp8_opt + (static_cast<std::size_t>(kvh) * fp8_stride_blks + blk) * 256u);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v_bytes[(lane * 8u + static_cast<std::uint32_t>(i)) * 4u + sub] =
            static_cast<unsigned char>((pv0 >> (8 * i)) & 0xFFu);
        v_bytes[(lane * 8u + 4u + static_cast<std::uint32_t>(i)) * 4u + sub] =
            static_cast<unsigned char>((pv1 >> (8 * i)) & 0xFFu);
      }
    }

    src_x = row + qg_elems + static_cast<std::size_t>(kvh) * HD;
    norm_w = k_norm_w;
    dst_x = k_cache + cache_off;
  }

  const uint4 xv = reinterpret_cast<const uint4*>(src_x)[lane];
  const uint4 wv = reinterpret_cast<const uint4*>(norm_w)[lane];
  const unsigned int xw[4] = {xv.x, xv.y, xv.z, xv.w};
  const unsigned int ww[4] = {wv.x, wv.y, wv.z, wv.w};
  float xf[8], wf[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[i]));
    const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[i]));
    xf[2 * i] = fx.x;
    xf[2 * i + 1] = fx.y;
    wf[2 * i] = fw.x;
    wf[2 * i + 1] = fw.y;
    sq += fx.x * fx.x + fx.y * fx.y;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float normed = __bfloat162float(__float2bfloat16_rn(xf[i] * inv_rms * (1.0f + wf[i])));
    sm[warp][lane * 8u + i] = normed;
  }
  __syncwarp();

  const std::uint32_t half_rot = rotary_dim >> 1;
  if (lane < half_rot) {
    std::uint32_t abs_pos = rope_base;
    if (pos_t != nullptr) {
      const std::uint32_t sec = lane % 3u;
      abs_pos = (sec == 0u) ? pos_t[tok] : ((sec == 1u) ? pos_h[tok] : pos_w[tok]);
    }
    const float angle = static_cast<float>(abs_pos) * c_mrope_inv_freq[lane];
    float sv, cv;
    sincosf(angle, &sv, &cv);
    const float x0 = sm[warp][lane];
    const float x1 = sm[warp][lane + half_rot];
    sm[warp][lane] = x0 * cv - x1 * sv;
    sm[warp][lane + half_rot] = x1 * cv + x0 * sv;
  }
  __syncwarp();

  unsigned int ow[4];
  float kf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v0 = sm[warp][lane * 8u + 2 * i];
    const float v1 = sm[warp][lane * 8u + 2 * i + 1];
    const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
    ow[i] = *reinterpret_cast<const unsigned int*>(&p);
    const float2 bf = __bfloat1622float2(p);
    kf[2 * i] = bf.x;
    kf[2 * i + 1] = bf.y;
  }
  reinterpret_cast<uint4*>(dst_x)[lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);

  // Optional inline FP8 shadow write for K (quantizing the exact post-mRoPE BF16 K!)
  if (!is_q && k_fp8_opt != nullptr && k_scale_opt != nullptr) {
    float ak = fmaxf(
        fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3]))),
        fmaxf(fmaxf(fabsf(kf[4]), fabsf(kf[5])), fmaxf(fabsf(kf[6]), fabsf(kf[7]))));
    ak = minicpmo_attn::warp_max(ak);
    const float ks = ak * (1.0f / 448.0f);
    const float inv_ks = (ak > 0.0f) ? (448.0f / ak) : 0.0f;
    const unsigned int pk0 = minicpmo_attn::pack4_e4m3(kf[0] * inv_ks, kf[1] * inv_ks,
                                                       kf[2] * inv_ks, kf[3] * inv_ks);
    const unsigned int pk1 = minicpmo_attn::pack4_e4m3(kf[4] * inv_ks, kf[5] * inv_ks,
                                                       kf[6] * inv_ks, kf[7] * inv_ks);
    const std::size_t total_pad = static_cast<std::size_t>(fp8_stride_blks) * 4u;
    unsigned char* my_k = k_fp8_opt + static_cast<std::size_t>(kvh_cur) * total_pad * 256u;
    *reinterpret_cast<uint2*>(my_k + static_cast<std::size_t>(kv_pos) * 256u + lane * 8u) =
        make_uint2(pk0, pk1);
    if (lane == 0u) k_scale_opt[static_cast<std::size_t>(kvh_cur) * total_pad + kv_pos] = ks;
  }
}

}  // namespace

void launch_attn_qkv_norm_mrope_cache(
    const void* qkv_bf16, const void* q_norm_w, const void* k_norm_w, const std::uint32_t* pos_t,
    const std::uint32_t* pos_h, const std::uint32_t* pos_w, std::uint32_t start_pos,
    const std::uint32_t* d_step_pos, void* q_out_bf16, void* gate_out_bf16, void* k_cache_bf16,
    void* v_cache_bf16, std::uint32_t num_tokens, std::uint32_t nq, std::uint32_t nkv,
    std::uint32_t head_dim, std::uint32_t rotary_dim, float theta, float eps, void* stream,
    const AttnFp8BankLayerView* fp8_opt) {
  if (num_tokens == 0u) return;
  (void)head_dim;
  ensure_mrope_inv_freq(rotary_dim, theta);
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t head_blocks = (nq + nkv + 3u) / 4u;
  const bool do_fp8 = (fp8_opt != nullptr && fp8_opt->k_fp8 != nullptr && fp8_opt->v_fp8 != nullptr);
  launch_pdl(attn_qkv_norm_mrope_cache_d256_kernel, dim3(head_blocks, num_tokens, 1u),
             dim3(128u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(qkv_bf16),
             static_cast<const __nv_bfloat16*>(q_norm_w),
             static_cast<const __nv_bfloat16*>(k_norm_w), pos_t, pos_h, pos_w, start_pos,
             d_step_pos, static_cast<__nv_bfloat16*>(q_out_bf16),
             static_cast<__nv_bfloat16*>(gate_out_bf16),
             static_cast<__nv_bfloat16*>(k_cache_bf16), static_cast<__nv_bfloat16*>(v_cache_bf16),
             do_fp8 ? fp8_opt->k_fp8 : nullptr, do_fp8 ? fp8_opt->v_fp8 : nullptr,
             do_fp8 ? fp8_opt->k_scale : nullptr, do_fp8 ? fp8_opt->v_scale : nullptr,
             do_fp8 ? fp8_opt->fp8_stride_blks : 0u, num_tokens, nq, nkv, rotary_dim, eps);

  // Maintain 64-token bounding boxes across newly completed 64-tok boundaries during decode/verify!
  if (do_fp8 && d_step_pos != nullptr && fp8_opt->k_mid_fp8 != nullptr) {
    launch_pdl(minicpmo_kv_block_bounds_update_tail, dim3(1u, nkv, 1u), dim3(256u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(k_cache_bf16), fp8_opt->k_mid_fp8,
               fp8_opt->k_rad_fp8, fp8_opt->k_mid_scale, fp8_opt->k_rad_scale, d_step_pos,
               num_tokens, nkv, fp8_opt->blk64_stride);
  }
}

void launch_attn_sync_fp8_kv(const void* k_cache_bf16, const void* v_cache_bf16,
                             const AttnFp8BankLayerView& fp8_view, std::uint32_t valid_len,
                             std::uint32_t seq_len, std::uint32_t nkv, void* stream) {
  if (seq_len <= valid_len || fp8_view.k_fp8 == nullptr) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t b4_start = valid_len >> 2;
  const std::uint32_t b4_end = (seq_len + 3u) >> 2;
  if (b4_end > b4_start) {
    launch_pdl(minicpmo_kv_to_fp8_range, dim3(b4_end - b4_start, nkv, 1u), dim3(128u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(k_cache_bf16),
               static_cast<const __nv_bfloat16*>(v_cache_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
               fp8_view.k_scale, fp8_view.v_scale, b4_start, seq_len, nkv,
               fp8_view.fp8_stride_blks);
  }
  const std::uint32_t b64_start = valid_len >> 6;
  const std::uint32_t b64_end = (seq_len + 63u) >> 6;
  if (b64_end > b64_start && fp8_view.k_mid_fp8 != nullptr) {
    launch_pdl(minicpmo_kv_block_bounds_64, dim3(b64_end - b64_start, nkv, 1u), dim3(256u, 1u, 1u),
               0u, s, static_cast<const __nv_bfloat16*>(k_cache_bf16), fp8_view.k_mid_fp8,
               fp8_view.k_rad_fp8, fp8_view.k_mid_scale, fp8_view.k_rad_scale, b64_start, seq_len,
               nkv, fp8_view.blk64_stride);
  }
}

void launch_attn_prefill_fp8_tc(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16, const void* gate_bf16,
    void* o_bf16_opt, std::uint8_t* o_fp4_opt, std::uint8_t* o_sf_swz_opt, float inv_g_a,
    const AttnFp8BankLayerView& fp8_view, std::uint32_t fp8_valid_len,
    std::uint16_t* blk_lists_scratch, std::uint16_t* blk_counts_scratch,
    std::uint32_t blk_list_stride, void* o_raw_tmp_bf16, std::uint32_t num_tokens,
    std::uint32_t start_pos, std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
    bool force_dense, void* stream) {
  if (num_tokens == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t total = start_pos + num_tokens;
  const std::uint32_t upd_from = std::min(start_pos, fp8_valid_len);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // 1. Incremental persistent FP8 KV update: ONLY quantize `[upd_from .. total)`!
  const std::uint32_t b4_start = upd_from >> 2;
  const std::uint32_t b4_end = (total + 3u) >> 2;
  if (b4_end > b4_start) {
    launch_pdl(minicpmo_kv_to_fp8_range, dim3(b4_end - b4_start, nkv, 1u), dim3(128u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(k_cache_bf16),
               static_cast<const __nv_bfloat16*>(v_cache_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
               fp8_view.k_scale, fp8_view.v_scale, b4_start, total, nkv,
               fp8_view.fp8_stride_blks);
  }

  // 2. Incremental 64-token KV bounding-box summaries (`K_mid`, `K_rad`) for `[upd_from .. total)`!
  const std::uint32_t b64_start = upd_from >> 6;
  const std::uint32_t b64_end = (total + 63u) >> 6;
  if (b64_end > b64_start && fp8_view.k_mid_fp8 != nullptr) {
    launch_pdl(minicpmo_kv_block_bounds_64, dim3(b64_end - b64_start, nkv, 1u), dim3(256u, 1u, 1u),
               0u, s, static_cast<const __nv_bfloat16*>(k_cache_bf16), fp8_view.k_mid_fp8,
               fp8_view.k_rad_fp8, fp8_view.k_mid_scale, fp8_view.k_rad_scale, b64_start, total,
               nkv, fp8_view.blk64_stride);
  }

  // Runtime sparse budget tunables (defaults: 4 sink + 28 local + 32 top-K distant = 64 blks = 4096 toks!)
  static const std::uint32_t kSinkBlks = 4u;
  static const std::uint32_t kLocalBlks = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SPARSE_LOCAL");
    if (e && *e) {
      int v = std::atoi(e);
      if (v >= 4 && v <= 64) return static_cast<std::uint32_t>(v);
    }
    return 28u;
  }();
  static const std::uint32_t kTopKDist = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SPARSE_TOPK");
    if (e && *e) {
      int v = std::atoi(e);
      if (v >= 4 && v <= 64) return static_cast<std::uint32_t>(v);
    }
    return 32u;
  }();
  static const float kRadWeight = []() -> float {
    const char* e = std::getenv("GLITTER_MINICPMO_SPARSE_RAD_WEIGHT");
    if (e && *e) return std::strtof(e, nullptr);
    return 1.0f;
  }();

  const std::uint32_t total_blks = (total + 63u) >> 6;
  const std::uint32_t sparse_budget_blks = kSinkBlks + kLocalBlks + kTopKDist;
  const bool use_sparse = (!force_dense) && (num_tokens >= 64u) &&
                          (total_blks > sparse_budget_blks) && (fp8_view.k_mid_fp8 != nullptr) &&
                          (blk_lists_scratch != nullptr) && (blk_counts_scratch != nullptr) &&
                          (sparse_budget_blks <= blk_list_stride);

  if (use_sparse) {
    ensure_block_select_smem_attr();
    const std::uint32_t num_q_groups = (num_tokens + 31u) >> 5;
    launch_pdl(minicpmo_attn_block_select_64, dim3(num_q_groups, nkv, 1u), dim3(256u, 1u, 1u),
               sizeof(BlockSelectSmem), s, static_cast<const __nv_bfloat16*>(q_bf16),
               fp8_view.k_mid_fp8, fp8_view.k_rad_fp8, fp8_view.k_mid_scale, fp8_view.k_rad_scale,
               blk_lists_scratch, blk_counts_scratch, num_tokens, start_pos, nq, nkv,
               fp8_view.blk64_stride, blk_list_stride, kSinkBlks, kLocalBlks, kTopKDist,
               inv_sqrt_d, kRadWeight);
  }

  if (num_tokens >= 64u) {
    // 16-token-tiled (128 M-rows/CTA) SM121 FP8 FlashAttention-2 with optional block-sparse
    // indirection AND zero-SMEM fused `O * sigmoid(gate) -> NVFP4 + 128x4 swz` epilogue!
    const bool fuse_fp4 = (o_fp4_opt != nullptr && o_sf_swz_opt != nullptr && gate_bf16 != nullptr);
    const std::uint32_t m_pad = fuse_fp4 ? ((num_tokens + 127u) & ~127u) : num_tokens;
    launch_pdl(minicpmo_prefill_attn_fp8_16tok, dim3((m_pad + 15u) / 16u, nkv, 1u),
               dim3(256u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8,
               fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale,
               static_cast<const __nv_bfloat16*>(gate_bf16),
               static_cast<__nv_bfloat16*>(o_raw_tmp_bf16), fuse_fp4 ? o_fp4_opt : nullptr,
               fuse_fp4 ? o_sf_swz_opt : nullptr, use_sparse ? blk_lists_scratch : nullptr,
               use_sparse ? blk_counts_scratch : nullptr, num_tokens, m_pad, start_pos, nq, nkv,
               fp8_view.fp8_stride_blks, blk_list_stride, inv_sqrt_d, inv_g_a);
    if (!fuse_fp4 && o_bf16_opt != nullptr) {
      launch_sigmoid_gate_mul_bf16(o_raw_tmp_bf16, gate_bf16, o_bf16_opt,
                                   num_tokens * nq * head_dim, stream);
    }
  } else {
    launch_pdl(minicpmo_prefill_attn_fp8_2tok, dim3((num_tokens + 1u) / 2u, nkv, 1u),
               dim3(128u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8,
               fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale,
               static_cast<__nv_bfloat16*>(o_raw_tmp_bf16), num_tokens, start_pos, nq, nkv,
               fp8_view.fp8_stride_blks, inv_sqrt_d);
    const std::uint32_t q_dim = nq * head_dim;
    if (o_fp4_opt != nullptr && o_sf_swz_opt != nullptr) {
      launch_sigmoid_gate_mul_quant_fp4(o_raw_tmp_bf16, gate_bf16, o_fp4_opt, o_sf_swz_opt,
                                        num_tokens, q_dim, inv_g_a, stream);
    } else if (o_bf16_opt != nullptr) {
      launch_sigmoid_gate_mul_bf16(o_raw_tmp_bf16, gate_bf16, o_bf16_opt, num_tokens * q_dim,
                                   stream);
    }
  }
}

void launch_attn_prefill_bf16_tc(const void* q_bf16, const void* k_cache_bf16,
                                 const void* v_cache_bf16, const void* gate_bf16, void* o_bf16_opt,
                                 std::uint8_t* o_fp4_opt, std::uint8_t* o_sf_swz_opt, float inv_g_a,
                                 void* o_raw_tmp_bf16, std::uint32_t num_tokens,
                                 std::uint32_t start_pos, std::uint32_t nq, std::uint32_t nkv,
                                 std::uint32_t head_dim, void* stream) {
  if (num_tokens == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  launch_pdl(minicpmo_prefill_attn_bf16_gqa8, dim3(num_tokens, nkv, 1u), dim3(64u, 1u, 1u), 0u, s,
             static_cast<const __nv_bfloat16*>(q_bf16),
             static_cast<const __nv_bfloat16*>(k_cache_bf16),
             static_cast<const __nv_bfloat16*>(v_cache_bf16),
             static_cast<__nv_bfloat16*>(o_raw_tmp_bf16), num_tokens, start_pos, nq, nkv,
             inv_sqrt_d);

  const std::uint32_t q_dim = nq * head_dim;
  if (o_fp4_opt != nullptr && o_sf_swz_opt != nullptr) {
    launch_sigmoid_gate_mul_quant_fp4(o_raw_tmp_bf16, gate_bf16, o_fp4_opt, o_sf_swz_opt,
                                      num_tokens, q_dim, inv_g_a, stream);
  } else if (o_bf16_opt != nullptr) {
    launch_sigmoid_gate_mul_bf16(o_raw_tmp_bf16, gate_bf16, o_bf16_opt, num_tokens * q_dim, stream);
  }
}

void launch_attn_decode_gqa8_fp8_splitk(
    const void* q_bf16, const AttnFp8BankLayerView& fp8_view, const void* gate_bf16, void* o_bf16,
    float* split_o_f32, float* split_ml_f32, float* blk_scores_f32, std::uint16_t* blk_lists_scratch,
    std::uint16_t* blk_counts_scratch, std::uint32_t blk_list_stride, std::uint32_t num_rows,
    const std::uint32_t* d_step_pos, std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
    std::uint32_t max_splits, bool force_dense, void* stream) {
  if (num_rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  static const std::uint32_t kSinkBlks = 4u;
  static const std::uint32_t kLocalBlks = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SPARSE_LOCAL");
    if (e && *e) {
      int v = std::atoi(e);
      if (v >= 4 && v <= 64) return static_cast<std::uint32_t>(v);
    }
    return 28u;
  }();
  static const std::uint32_t kTopKDist = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SPARSE_TOPK");
    if (e && *e) {
      int v = std::atoi(e);
      if (v >= 4 && v <= 64) return static_cast<std::uint32_t>(v);
    }
    return 32u;
  }();
  static const float kRadWeight = []() -> float {
    const char* e = std::getenv("GLITTER_MINICPMO_SPARSE_RAD_WEIGHT");
    if (e && *e) return std::strtof(e, nullptr);
    return 1.0f;
  }();

  const std::uint32_t budget_blks = kSinkBlks + kLocalBlks + kTopKDist;
  const bool can_sparse = (!force_dense) && (fp8_view.k_mid_fp8 != nullptr) &&
                          (blk_scores_f32 != nullptr) && (blk_lists_scratch != nullptr) &&
                          (blk_counts_scratch != nullptr) && (budget_blks <= blk_list_stride);

  if (can_sparse) {
    // 48-CTA bounding-box scorer + 2-CTA Top-K merge (both early-exit in 10 ns when seq <= 4096!)
    launch_pdl(minicpmo_decode_blk_score_64, dim3(24u, nkv, 1u), dim3(128u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_mid_fp8, fp8_view.k_rad_fp8,
               fp8_view.k_mid_scale, fp8_view.k_rad_scale, blk_scores_f32, d_step_pos, num_rows,
               nq, nkv, fp8_view.blk64_stride, kSinkBlks, kLocalBlks, kTopKDist, inv_sqrt_d,
               kRadWeight);
    launch_pdl(minicpmo_decode_blk_topk_merge, dim3(1u, nkv, 1u), dim3(256u, 1u, 1u), 0u, s,
               blk_scores_f32, blk_lists_scratch, blk_counts_scratch, d_step_pos, num_rows,
               blk_list_stride, kSinkBlks, kLocalBlks, kTopKDist);
  }

  const std::uint32_t num_pairs = (num_rows + 1u) >> 1;
  const std::uint32_t base_ctas = std::max(1u, num_pairs * nkv);
  const std::uint32_t num_splits =
      std::clamp((96u + base_ctas - 1u) / base_ctas, 1u, std::max(1u, max_splits));
  const std::uint32_t force_dense_u32 = can_sparse ? 0u : 1u;

  launch_pdl(minicpmo_decode_attn_gqa8_fp8_splitk, dim3(num_splits, num_pairs, nkv),
             dim3(128u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8,
             fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, split_o_f32,
             split_ml_f32, d_step_pos, num_rows, nq, nkv, fp8_view.fp8_stride_blks, blk_list_stride,
             num_splits, budget_blks, force_dense_u32, inv_sqrt_d);

  launch_pdl(minicpmo_decode_attn_gqa8_fp8_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u,
             s, split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
             static_cast<__nv_bfloat16*>(o_bf16), d_step_pos, num_rows, nq, nkv, num_splits,
             budget_blks, force_dense_u32);
}

void launch_attn_decode_gqa8_splitk(const void* q_bf16, const void* k_cache_bf16,
                                    const void* v_cache_bf16, const void* gate_bf16, void* o_bf16,
                                    float* split_o_f32, float* split_ml_f32,
                                    std::uint32_t num_rows, const std::uint32_t* d_step_pos,
                                    std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
                                    std::uint32_t max_splits, void* stream) {
  if (num_rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  // Target 96 CTAs (2 CTAs/SM across GB10's 48 SMs) for full 235+ GB/s saturation at 128K-256K;
  // dynamic `eff_splits` inside both kernels guarantees instant exit with zero overhead at short ctx!
  const std::uint32_t base_ctas = std::max(1u, num_rows * nkv);
  const std::uint32_t target_ctas = 96u;
  const std::uint32_t num_splits =
      std::clamp((target_ctas + base_ctas - 1u) / base_ctas, 1u, std::max(1u, max_splits));
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  launch_pdl(minicpmo_decode_attn_gqa8_splitk, dim3(num_splits, num_rows, nkv), dim3(64u, 1u, 1u),
             0u, s, static_cast<const __nv_bfloat16*>(q_bf16),
             static_cast<const __nv_bfloat16*>(k_cache_bf16),
             static_cast<const __nv_bfloat16*>(v_cache_bf16), split_o_f32, split_ml_f32, d_step_pos,
             num_rows, nq, nkv, num_splits, inv_sqrt_d);

  launch_pdl(minicpmo_decode_attn_gqa8_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u, s,
             split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
             static_cast<__nv_bfloat16*>(o_bf16), d_step_pos, nq, nkv, num_splits);
}

}  // namespace glitter::minicpmo
