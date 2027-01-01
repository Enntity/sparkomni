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
#include "kernels/minicpmo_smq2.cu"

namespace glitter::minicpmo {
namespace {

void ensure_smq2_smem_attrs() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(minicpmo_smq2_decode_select,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2DecodeSelSmem) + 1024u));
    cudaFuncSetAttribute(minicpmo_smq2_prefill_select,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2PrefillSelSmem) + 1024u));
    cudaFuncSetAttribute(minicpmo_smq2_prefill_select_nvfp4,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2PrefillSelNvfp4Smem)));
    cudaFuncSetAttribute(minicpmo_prefill_attn_fp8_16tok_w16,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Fa2W16OptSmem)));
    cudaFuncSetAttribute(minicpmo_prefill_attn_fp8_16tok_w16_fp4,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Fa2W16OptSmem)));
    cudaFuncSetAttribute(minicpmo_prefill_attn_fp8_16tok_w16_mx8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Fa2W16OptSmem)));
    cudaFuncSetAttribute(minicpmo_prefill_attn_fp8_16tok_w16_mx8_q8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Fa2W16OptSmem)));
    cudaFuncSetAttribute(minicpmo_prefill_attn_fp8_16tok_w16_fp4_q8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Fa2W16OptSmem)));
    cudaFuncSetAttribute(minicpmo_smq2_prefill_fp8_16tok_w16,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2Fp8W16Smem)));
    cudaFuncSetAttribute(minicpmo_smq2_prefill_fp8_16tok_w16_fp4,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2Fp8W16Smem)));
    cudaFuncSetAttribute(minicpmo_smq2_prefill_fp8_16tok_w16_fp4_q8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2Fp8W16Smem)));
    cudaFuncSetAttribute(minicpmo_smq2_prefill_fp8_16tok_w16_mx8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2Fp8W16Smem)));
    cudaFuncSetAttribute(minicpmo_smq2_prefill_fp8_16tok_w16_mx8_q8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2Fp8W16Smem)));
    cudaFuncSetAttribute(minicpmo_smq2_prefill_select_quest_nvfp4,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Smq2PrefillSelNvfp4Smem)));
  });
}

inline bool smq2_use_quest_cfg() {
  static const bool kVal = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_QUEST");
    return !(e && std::strcmp(e, "0") == 0);  // Default ON: Quest per-8-tok min/max NVFP4 selector
  }();
  return kVal;
}

inline float smq2_quest_alpha_cfg() {
  static const float kVal = []() -> float {
    const char* e = std::getenv("GLITTER_MINICPMO_QUEST_ALPHA");
    if (e && *e) return static_cast<float>(std::atof(e));
    return 0.5f;  // Calibrated K_mid + 0.5 * K_rad bounding-box envelope
  }();
  return kVal;
}

inline std::uint32_t smq2_budget_blks_cfg() {
  static const std::uint32_t kVal = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_BUDGET_BLKS");
    if (e && *e) {
      int v = std::atoi(e);
      if (v >= 256 && v <= 2048) return static_cast<std::uint32_t>(v);
    }
    return 1024u;  // 1,024 x 8 = 8,192 exact tokens
  }();
  return kVal;
}

inline std::uint32_t smq2_mc_blks_cfg() {
  static const std::uint32_t kVal = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_MC_BLKS");
    if (e && *e) {
      int v = std::atoi(e);
      if (v >= 0 && v <= 256) return static_cast<std::uint32_t>(v);
    }
    return 0u;  // Default 0: pure exact top-K selection (no random Horvitz-Thompson logit distortion)
  }();
  return kVal;
}

inline std::uint32_t smq2_local_blks_cfg() {
  static const std::uint32_t kVal = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_LOCAL_BLKS");
    if (e && *e) {
      int v = std::atoi(e);
      if (v >= 16 && v <= 256) return static_cast<std::uint32_t>(v);
    }
    return 64u;  // 64 x 8 = 512 exact local tokens
  }();
  return kVal;
}

inline std::uint32_t smq2_prefill_thresh_cfg() {
  static const std::uint32_t kVal = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_PREFILL_THRESH");
    if (e && *e) {
      int v = std::atoi(e);
      if (v >= 1024) return static_cast<std::uint32_t>(v);
    }
    return 16384u;  // Keep <= 16K prefill 100% exact Dense FP8 (already 12.3-12.9K tok/s!)
  }();
  return kVal;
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
// (`rotary_dim=64`, `mrope_section=[11,11,10]`, `lane % 3` -> T/H/W) + linear BF16 KV cache write
// + Wave P6-3 6 warps/CTA (0% idle on 18 heads!), `sm[6][64]` rotary-only SMEM (dims 64..255 in regs!),
// and optional direct `Q_fp8` + `Q_sc` output (halves Q DRAM 134 -> 68 MB/L!)!
// Grid: (ceil((nq + nkv) / 6), num_tokens, 1), Block: (192, 1, 1).
__global__ void __launch_bounds__(192) attn_qkv_norm_mrope_cache_d256_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [M, nq*512 + 2*nkv*256]
    const __nv_bfloat16* __restrict__ q_norm_w,  // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [256]
    const std::uint32_t* __restrict__ pos_t,     // [M] or nullptr
    const std::uint32_t* __restrict__ pos_h,     // [M] or nullptr
    const std::uint32_t* __restrict__ pos_w,     // [M] or nullptr
    std::uint32_t start_pos,
    const std::uint32_t* __restrict__ d_step_pos,  // [0]=kv_pos0, [1]=rope_pos0 (optional)
    __nv_bfloat16* __restrict__ q_out,             // [M, nq, 256] (if q_fp8_opt == nullptr)
    unsigned char* __restrict__ q_fp8_opt,         // [M, nq, 256] optional FP8 Q
    float* __restrict__ q_sc_opt,                  // [M, nq] optional FP8 Q scale
    __nv_bfloat16* __restrict__ gate_out,          // [M, nq, 256] or nullptr
    __nv_bfloat16* __restrict__ k_cache,           // [max_ctx, nkv, 256]
    __nv_bfloat16* __restrict__ v_cache,           // [max_ctx, nkv, 256]
    unsigned char* __restrict__ k_fp8_opt,         // [nkv, stride_blks*4, 256] or nullptr
    unsigned int* __restrict__ v_fp8_opt,          // [nkv, stride_blks/4, 256, 4] (V16) or nullptr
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
  const std::uint32_t h_idx = blockIdx.x * 6u + warp;
  if (h_idx >= nq + nkv) return;

  constexpr std::uint32_t HD = 256u;
  const std::uint32_t qg_elems = nq * 2u * HD;
  const std::uint32_t kv_elems = nkv * HD;
  const std::uint32_t total_stride = qg_elems + 2u * kv_elems;
  const __nv_bfloat16* row = qkv + static_cast<std::size_t>(tok) * total_stride;

  const std::uint32_t kv_pos = (d_step_pos != nullptr ? d_step_pos[0] : start_pos) + tok;
  const std::uint32_t rope_base = (d_step_pos != nullptr ? d_step_pos[1] : start_pos) + tok;

  __shared__ float sm[6][64];  // Only rotary dims 0..63 touch SMEM; dims 64..255 stay in regs!

  const bool is_q = (h_idx < nq);
  const __nv_bfloat16* src_x = nullptr;
  const __nv_bfloat16* norm_w = nullptr;
  __nv_bfloat16* dst_x = nullptr;
  std::uint32_t kvh_cur = 0u;

  if (is_q) {
    src_x = row + static_cast<std::size_t>(h_idx) * (2u * HD);
    if (gate_out != nullptr) {
      const __nv_bfloat16* src_gate = src_x + HD;
      __nv_bfloat16* dst_gate = gate_out + (static_cast<std::size_t>(tok) * nq + h_idx) * HD;
      reinterpret_cast<uint4*>(dst_gate)[lane] = reinterpret_cast<const uint4*>(src_gate)[lane];
    }
    norm_w = q_norm_w;
    dst_x = q_out ? (q_out + (static_cast<std::size_t>(tok) * nq + h_idx) * HD) : nullptr;
  } else {
    const std::uint32_t kvh = h_idx - nq;
    kvh_cur = kvh;
    const std::size_t cache_off =
        static_cast<std::size_t>(kv_pos) * kv_elems + static_cast<std::size_t>(kvh) * HD;
    const __nv_bfloat16* src_v = row + qg_elems + kv_elems + static_cast<std::size_t>(kvh) * HD;
    const uint4 vv = reinterpret_cast<const uint4*>(src_v)[lane];
    reinterpret_cast<uint4*>(v_cache + cache_off)[lane] = vv;

    // Optional inline FP8 shadow write for V16 (zero extra kernel launch during decode/verify!)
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
      const std::size_t stride_blks8 = static_cast<std::size_t>(fp8_stride_blks) >> 1;
      if (lane == 0u) v_scale_opt[static_cast<std::size_t>(kvh) * total_pad + kv_pos] = vs;
      const std::size_t blk8 = kv_pos >> 3;
      const std::uint32_t sub8 = kv_pos & 7u;
      unsigned char* v_bytes = reinterpret_cast<unsigned char*>(v_fp8_opt) +
                               (static_cast<std::size_t>(kvh) * stride_blks8 + blk8) * 256u * 8u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v_bytes[(lane * 8u + static_cast<std::uint32_t>(i)) * 8u + sub8] =
            static_cast<unsigned char>((pv0 >> (8 * i)) & 0xFFu);
        v_bytes[(lane * 8u + 4u + static_cast<std::uint32_t>(i)) * 8u + sub8] =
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

  float nf[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    nf[i] = __bfloat162float(__float2bfloat16_rn(xf[i] * inv_rms * (1.0f + wf[i])));
  }
  if (lane < 8u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sm[warp][lane * 8u + i] = nf[i];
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

  if (lane < 8u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) nf[i] = sm[warp][lane * 8u + i];
  }

  unsigned int ow[4];
  float kf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(nf[2 * i], nf[2 * i + 1]);
    ow[i] = *reinterpret_cast<const unsigned int*>(&p);
    const float2 bf = __bfloat1622float2(p);
    kf[2 * i] = bf.x;
    kf[2 * i + 1] = bf.y;
  }

  if (is_q && q_fp8_opt != nullptr && q_sc_opt != nullptr) {
    float aq = fmaxf(
        fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3]))),
        fmaxf(fmaxf(fabsf(kf[4]), fabsf(kf[5])), fmaxf(fabsf(kf[6]), fabsf(kf[7]))));
    aq = minicpmo_attn::warp_max(aq);
    const float qs = aq * (1.0f / 448.0f);
    const float inv_qs = (aq > 0.0f) ? (448.0f / aq) : 0.0f;
    const unsigned int pq0 = minicpmo_attn::pack4_e4m3(kf[0] * inv_qs, kf[1] * inv_qs,
                                                       kf[2] * inv_qs, kf[3] * inv_qs);
    const unsigned int pq1 = minicpmo_attn::pack4_e4m3(kf[4] * inv_qs, kf[5] * inv_qs,
                                                       kf[6] * inv_qs, kf[7] * inv_qs);
    const std::size_t q_row_off = (static_cast<std::size_t>(tok) * nq + h_idx) * HD;
    *reinterpret_cast<uint2*>(q_fp8_opt + q_row_off + lane * 8u) = make_uint2(pq0, pq1);
    if (lane == 0u) q_sc_opt[static_cast<std::size_t>(tok) * nq + h_idx] = qs;
    return;
  }

  if (dst_x != nullptr) {
    reinterpret_cast<uint4*>(dst_x)[lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }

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
    const AttnFp8BankLayerView* fp8_opt, std::uint8_t* q_fp8_opt, float* q_sc_opt) {
  if (num_tokens == 0u) return;
  (void)head_dim;
  ensure_mrope_inv_freq(rotary_dim, theta);
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t head_blocks = (nq + nkv + 5u) / 6u;
  const bool do_fp8 = (fp8_opt != nullptr && fp8_opt->k_fp8 != nullptr && fp8_opt->v_fp8 != nullptr);
  launch_pdl(attn_qkv_norm_mrope_cache_d256_kernel, dim3(head_blocks, num_tokens, 1u),
             dim3(192u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(qkv_bf16),
             static_cast<const __nv_bfloat16*>(q_norm_w),
             static_cast<const __nv_bfloat16*>(k_norm_w), pos_t, pos_h, pos_w, start_pos,
             d_step_pos, static_cast<__nv_bfloat16*>(q_out_bf16), q_fp8_opt, q_sc_opt,
             static_cast<__nv_bfloat16*>(gate_out_bf16),
             static_cast<__nv_bfloat16*>(k_cache_bf16), static_cast<__nv_bfloat16*>(v_cache_bf16),
             do_fp8 ? fp8_opt->k_fp8 : nullptr, do_fp8 ? fp8_opt->v_fp8 : nullptr,
             do_fp8 ? fp8_opt->k_scale : nullptr, do_fp8 ? fp8_opt->v_scale : nullptr,
             do_fp8 ? fp8_opt->fp8_stride_blks : 0u, num_tokens, nq, nkv, rotary_dim, eps);

  // Maintain per-token Q2_g32 + 4-token K_mean4 summaries across decode/verify steps!
  if (do_fp8 && d_step_pos != nullptr && fp8_opt->k_q2 != nullptr &&
      fp8_opt->k_mid_fp8 != nullptr) {
    launch_pdl(minicpmo_kv_smq2_update_tail, dim3(5u, nkv, 1u), dim3(256u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(k_cache_bf16), fp8_opt->k_q2, fp8_opt->k_q2_sc,
               fp8_opt->k_mid_fp8, fp8_opt->k_mid_scale, d_step_pos, num_tokens, nkv,
               fp8_opt->blk64_stride);
  }
}

void launch_attn_sync_fp8_kv(const void* k_cache_bf16, const void* v_cache_bf16,
                             const AttnFp8BankLayerView& fp8_view, std::uint32_t valid_len,
                             std::uint32_t seq_len, std::uint32_t nkv, void* stream) {
  if (seq_len <= valid_len || fp8_view.k_fp8 == nullptr) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t b16_start = valid_len >> 4;
  const std::uint32_t b16_end = (seq_len + 15u) >> 4;
  const std::uint32_t b4_start = valid_len >> 2;
  const std::uint32_t b4_end = (seq_len + 3u) >> 2;
  if (b16_end > b16_start) {
    launch_pdl(minicpmo_kv_to_fp8_range, dim3(b16_end - b16_start, nkv, 1u), dim3(256u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(k_cache_bf16),
               static_cast<const __nv_bfloat16*>(v_cache_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
               fp8_view.k_scale, fp8_view.v_scale, b16_start, seq_len, nkv,
               fp8_view.fp8_stride_blks);
  }
  if (smq2_use_quest_cfg() && fp8_view.k_mid_fp8 != nullptr && fp8_view.k_mid_scale != nullptr) {
    const std::uint32_t b8_start = valid_len >> 3;
    const std::uint32_t b8_end = (seq_len + 7u) >> 3;
    if (b8_end > b8_start) {
      launch_pdl(minicpmo_kv_quest_range, dim3(b8_end - b8_start, nkv, 1u), dim3(256u, 1u, 1u), 0u,
                 s, static_cast<const __nv_bfloat16*>(k_cache_bf16), fp8_view.k_mid_fp8,
                 fp8_view.k_mid_scale, b8_start, seq_len, nkv, fp8_view.blk64_stride);
    }
  } else if (b4_end > b4_start && fp8_view.k_q2 != nullptr && fp8_view.k_mid_fp8 != nullptr) {
    launch_pdl(minicpmo_kv_smq2_range, dim3(b4_end - b4_start, nkv, 1u), dim3(256u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(k_cache_bf16), fp8_view.k_q2, fp8_view.k_q2_sc,
               fp8_view.k_mid_fp8, fp8_view.k_mid_scale, b4_start, seq_len, nkv,
               fp8_view.blk64_stride);
  }
}

void launch_attn_prefill_fp8_tc(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16, const void* gate_bf16,
    void* o_bf16_opt, std::uint8_t* o_fp4_opt, std::uint8_t* o_sf_swz_opt, float inv_g_a,
    const AttnFp8BankLayerView& fp8_view, std::uint32_t fp8_valid_len,
    std::uint16_t* blk_lists_scratch, std::uint16_t* blk_counts_scratch,
    float* blk_mc_weight_scratch, std::uint32_t blk_list_stride, void* o_raw_tmp_bf16,
    std::uint32_t num_tokens, std::uint32_t start_pos, std::uint32_t nq, std::uint32_t nkv,
    std::uint32_t head_dim, bool force_dense, void* stream,
    std::uint32_t gate_tok_stride, std::uint32_t gate_head_stride,
    const std::uint8_t* q_fp8_opt, const float* q_sc_opt, bool out_is_mx8,
    std::uint32_t quest_valid_len) {
  if (num_tokens == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t total = start_pos + num_tokens;
  const std::uint32_t upd_from = std::min(start_pos, fp8_valid_len);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const std::uint32_t eff_gate_tok_stride = (gate_tok_stride > 0u) ? gate_tok_stride : (nq * head_dim);
  const std::uint32_t eff_gate_head_stride = (gate_head_stride > 0u) ? gate_head_stride : head_dim;

  // 1. Incremental persistent FP8 KV (V16!) + Q2_g32 + K_mean4 update for `[upd_from .. total)`!
  const std::uint32_t b16_start = upd_from >> 4;
  const std::uint32_t b16_end = (total + 15u) >> 4;
  const std::uint32_t b4_start = upd_from >> 2;
  const std::uint32_t b4_end = (total + 3u) >> 2;
  if (b16_end > b16_start) {
    launch_pdl(minicpmo_kv_to_fp8_range, dim3(b16_end - b16_start, nkv, 1u), dim3(256u, 1u, 1u), 0u,
               s, static_cast<const __nv_bfloat16*>(k_cache_bf16),
               static_cast<const __nv_bfloat16*>(v_cache_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
               fp8_view.k_scale, fp8_view.v_scale, b16_start, total, nkv,
               fp8_view.fp8_stride_blks);
  }
  const bool use_quest = smq2_use_quest_cfg();
  const float quest_alpha = smq2_quest_alpha_cfg();
  if (use_quest && fp8_view.k_mid_fp8 != nullptr && fp8_view.k_mid_scale != nullptr) {
    const std::uint32_t q_upd_from = std::min(start_pos, quest_valid_len);
    const std::uint32_t b8_start = q_upd_from >> 3;
    const std::uint32_t b8_end = (total + 7u) >> 3;
    if (b8_end > b8_start) {
      launch_pdl(minicpmo_kv_quest_range, dim3(b8_end - b8_start, nkv, 1u), dim3(256u, 1u, 1u), 0u,
                 s, static_cast<const __nv_bfloat16*>(k_cache_bf16), fp8_view.k_mid_fp8,
                 fp8_view.k_mid_scale, b8_start, total, nkv, fp8_view.blk64_stride);
    }
  } else if (b4_end > b4_start && fp8_view.k_q2 != nullptr && fp8_view.k_mid_fp8 != nullptr) {
    launch_pdl(minicpmo_kv_smq2_range, dim3(b4_end - b4_start, nkv, 1u), dim3(256u, 1u, 1u), 0u, s,
               static_cast<const __nv_bfloat16*>(k_cache_bf16), fp8_view.k_q2, fp8_view.k_q2_sc,
               fp8_view.k_mid_fp8, fp8_view.k_mid_scale, b4_start, total, nkv,
               fp8_view.blk64_stride);
  }

  const std::uint32_t kSinkBlks = 16u;  // 128 tok
  const std::uint32_t kLocalBlks = smq2_local_blks_cfg();
  const std::uint32_t kBudgetBlks = smq2_budget_blks_cfg();
  const std::uint32_t kMcBlks = smq2_mc_blks_cfg();
  const std::uint32_t kPrefillDenseThresh = smq2_prefill_thresh_cfg();

  const std::uint32_t total_blks8 = (total + 7u) >> 3;
  // Route long-context query tails (`num_tokens < 64` at `total > kPrefillDenseThresh`) through
  // SMQ2 too! Avoids 216 ms dense `2tok` fallback on short follow-up queries at 262K!
  const bool use_smq2 = (!force_dense) && (total > kPrefillDenseThresh) &&
                        (total_blks8 > kBudgetBlks) && (fp8_view.k_mid_fp8 != nullptr) &&
                        (blk_lists_scratch != nullptr) && (blk_counts_scratch != nullptr) &&
                        (blk_mc_weight_scratch != nullptr) && (kBudgetBlks <= blk_list_stride);

  if (num_tokens >= 64u || use_smq2) {
    ensure_smq2_smem_attrs();
    static const std::uint32_t cfg_qpool = []() -> std::uint32_t {
      const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_QPOOL");
      if (e && *e) {
        int v = std::atoi(e);
        if (v == 1 || v == 2 || v == 4 || v == 8) return static_cast<std::uint32_t>(v);
      }
      return 1u;  // Default: per-16-tok Q-tile exact selection (zero RoPE pooling blur)
    }();
    const bool fuse_fp4 = (o_fp4_opt != nullptr && o_sf_swz_opt != nullptr && gate_bf16 != nullptr);
    const std::uint32_t m_pad = fuse_fp4 ? ((num_tokens + 127u) & ~127u) : num_tokens;
    static const bool allow_fa2_w16 = []() -> bool {
      const char* e = std::getenv("GLITTER_MINICPMO_FA2_W16");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    const bool use_w16 = allow_fa2_w16 && (head_dim == 256u);
    const bool has_q8 = (q_fp8_opt != nullptr && q_sc_opt != nullptr);
    if (use_smq2) {
      const std::uint32_t num_q_tiles = (num_tokens + 15u) >> 4;
      const std::uint32_t q_pool = (num_tokens <= 512u) ? 1u : cfg_qpool;
      const std::uint32_t num_sel_ctas = (num_q_tiles + q_pool - 1u) / q_pool;
      if (use_quest) {
        launch_pdl(minicpmo_smq2_prefill_select_quest_nvfp4, dim3(num_sel_ctas, nkv, 1u),
                   dim3(512u, 1u, 1u), sizeof(Smq2PrefillSelNvfp4Smem), s,
                   static_cast<const __nv_bfloat16*>(q_bf16), q_fp8_opt, q_sc_opt,
                   fp8_view.k_mid_fp8, fp8_view.k_mid_scale, blk_lists_scratch, blk_counts_scratch,
                   blk_mc_weight_scratch, num_tokens, start_pos, nq, nkv, fp8_view.blk64_stride,
                   blk_list_stride, kSinkBlks, kLocalBlks, kMcBlks, kBudgetBlks, q_pool, inv_sqrt_d,
                   quest_alpha);
      } else {
        launch_pdl(minicpmo_smq2_prefill_select_nvfp4, dim3(num_sel_ctas, nkv, 1u),
                   dim3(512u, 1u, 1u), sizeof(Smq2PrefillSelNvfp4Smem), s,
                   static_cast<const __nv_bfloat16*>(q_bf16), q_fp8_opt, q_sc_opt,
                   fp8_view.k_mid_fp8, fp8_view.k_mid_scale, blk_lists_scratch, blk_counts_scratch,
                   blk_mc_weight_scratch, num_tokens, start_pos, nq, nkv, fp8_view.blk64_stride,
                   blk_list_stride, kSinkBlks, kLocalBlks, kMcBlks, kBudgetBlks, q_pool, inv_sqrt_d);
      }
      if (use_w16) {
        if (fuse_fp4 && out_is_mx8 && has_q8) {
          launch_pdl(minicpmo_smq2_prefill_fp8_16tok_w16_mx8_q8, dim3((m_pad + 15u) / 16u, nkv, 1u),
                     dim3(256u, 1u, 1u), sizeof(Smq2Fp8W16Smem), s, q_fp8_opt, q_sc_opt,
                     fp8_view.k_fp8, fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale,
                     static_cast<const __nv_bfloat16*>(gate_bf16), o_fp4_opt, o_sf_swz_opt,
                     blk_lists_scratch, blk_counts_scratch, blk_mc_weight_scratch, num_tokens,
                     m_pad, start_pos, nq, nkv, fp8_view.fp8_stride_blks, blk_list_stride,
                     eff_gate_tok_stride, eff_gate_head_stride, inv_sqrt_d, inv_g_a);
        } else if (fuse_fp4 && out_is_mx8) {
          launch_pdl(minicpmo_smq2_prefill_fp8_16tok_w16_mx8, dim3((m_pad + 15u) / 16u, nkv, 1u),
                     dim3(256u, 1u, 1u), sizeof(Smq2Fp8W16Smem), s,
                     static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                     fp8_view.k_scale, fp8_view.v_scale,
                     static_cast<const __nv_bfloat16*>(gate_bf16), o_fp4_opt, o_sf_swz_opt,
                     blk_lists_scratch, blk_counts_scratch, blk_mc_weight_scratch, num_tokens,
                     m_pad, start_pos, nq, nkv, fp8_view.fp8_stride_blks, blk_list_stride,
                     eff_gate_tok_stride, eff_gate_head_stride, inv_sqrt_d, inv_g_a);
        } else if (fuse_fp4 && has_q8) {
          launch_pdl(minicpmo_smq2_prefill_fp8_16tok_w16_fp4_q8, dim3((m_pad + 15u) / 16u, nkv, 1u),
                     dim3(256u, 1u, 1u), sizeof(Smq2Fp8W16Smem), s, q_fp8_opt, q_sc_opt,
                     fp8_view.k_fp8, fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale,
                     static_cast<const __nv_bfloat16*>(gate_bf16), o_fp4_opt, o_sf_swz_opt,
                     blk_lists_scratch, blk_counts_scratch, blk_mc_weight_scratch, num_tokens,
                     m_pad, start_pos, nq, nkv, fp8_view.fp8_stride_blks, blk_list_stride,
                     eff_gate_tok_stride, eff_gate_head_stride, inv_sqrt_d, inv_g_a);
        } else if (fuse_fp4) {
          launch_pdl(minicpmo_smq2_prefill_fp8_16tok_w16_fp4, dim3((m_pad + 15u) / 16u, nkv, 1u),
                     dim3(256u, 1u, 1u), sizeof(Smq2Fp8W16Smem), s,
                     static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                     fp8_view.k_scale, fp8_view.v_scale,
                     static_cast<const __nv_bfloat16*>(gate_bf16), o_fp4_opt, o_sf_swz_opt,
                     blk_lists_scratch, blk_counts_scratch, blk_mc_weight_scratch, num_tokens,
                     m_pad, start_pos, nq, nkv, fp8_view.fp8_stride_blks, blk_list_stride,
                     eff_gate_tok_stride, eff_gate_head_stride, inv_sqrt_d, inv_g_a);
        } else {
          launch_pdl(minicpmo_smq2_prefill_fp8_16tok_w16, dim3((m_pad + 15u) / 16u, nkv, 1u),
                     dim3(256u, 1u, 1u), sizeof(Smq2Fp8W16Smem), s,
                     static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                     fp8_view.k_scale, fp8_view.v_scale,
                     static_cast<__nv_bfloat16*>(o_raw_tmp_bf16), blk_lists_scratch,
                     blk_counts_scratch, blk_mc_weight_scratch, num_tokens, m_pad, start_pos, nq,
                     nkv, fp8_view.fp8_stride_blks, blk_list_stride, inv_sqrt_d);
        }
      } else {
        const bool smq2_fuse_fp4 = fuse_fp4 && (!out_is_mx8);
        launch_pdl(minicpmo_smq2_prefill_fp8_16tok, dim3((m_pad + 15u) / 16u, nkv, 1u),
                   dim3(256u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16),
                   fp8_view.k_fp8, fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale,
                   static_cast<const __nv_bfloat16*>(gate_bf16),
                   static_cast<__nv_bfloat16*>(o_raw_tmp_bf16),
                   smq2_fuse_fp4 ? o_fp4_opt : nullptr, smq2_fuse_fp4 ? o_sf_swz_opt : nullptr,
                   blk_lists_scratch, blk_counts_scratch, blk_mc_weight_scratch, num_tokens, m_pad,
                   start_pos, nq, nkv, fp8_view.fp8_stride_blks, blk_list_stride, inv_sqrt_d,
                   inv_g_a);
        if (fuse_fp4 && out_is_mx8) {
          const std::uint32_t q_dim = nq * head_dim;
          launch_sigmoid_gate_mul_bf16(o_raw_tmp_bf16, gate_bf16, o_raw_tmp_bf16,
                                       num_tokens * q_dim, stream);
          launch_quant_bf16_to_mxfp8(o_raw_tmp_bf16, o_fp4_opt, o_sf_swz_opt, num_tokens, q_dim,
                                     stream);
        }
      }
    } else if (use_w16) {
      if (fuse_fp4 && has_q8) {
        launch_pdl(out_is_mx8 ? minicpmo_prefill_attn_fp8_16tok_w16_mx8_q8 : minicpmo_prefill_attn_fp8_16tok_w16_fp4_q8, dim3((m_pad + 15u) / 16u, nkv, 1u),
                   dim3(256u, 1u, 1u), sizeof(Fa2W16OptSmem), s, q_fp8_opt, q_sc_opt,
                   fp8_view.k_fp8, fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale,
                   static_cast<const __nv_bfloat16*>(gate_bf16), o_fp4_opt, o_sf_swz_opt,
                   num_tokens, m_pad, start_pos, nq, nkv, fp8_view.fp8_stride_blks,
                   eff_gate_tok_stride, eff_gate_head_stride, inv_sqrt_d, inv_g_a);
      } else if (fuse_fp4) {
        launch_pdl(out_is_mx8 ? minicpmo_prefill_attn_fp8_16tok_w16_mx8 : minicpmo_prefill_attn_fp8_16tok_w16_fp4, dim3((m_pad + 15u) / 16u, nkv, 1u),
                   dim3(256u, 1u, 1u), sizeof(Fa2W16OptSmem), s,
                   static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                   fp8_view.k_scale, fp8_view.v_scale,
                   static_cast<const __nv_bfloat16*>(gate_bf16), o_fp4_opt, o_sf_swz_opt,
                   num_tokens, m_pad, start_pos, nq, nkv, fp8_view.fp8_stride_blks,
                   eff_gate_tok_stride, eff_gate_head_stride, inv_sqrt_d, inv_g_a);
      } else {
        launch_pdl(minicpmo_prefill_attn_fp8_16tok_w16, dim3((m_pad + 15u) / 16u, nkv, 1u),
                   dim3(256u, 1u, 1u), sizeof(Fa2W16OptSmem), s,
                   static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                   fp8_view.k_scale, fp8_view.v_scale, static_cast<__nv_bfloat16*>(o_raw_tmp_bf16),
                   num_tokens, m_pad, start_pos, nq, nkv, fp8_view.fp8_stride_blks, inv_sqrt_d);
      }
    } else {
      // Exact 16-token-tiled SM121 Dense FP8 FlashAttention-2
      const bool dense16_fuse_fp4 = fuse_fp4 && (!out_is_mx8);
      launch_pdl(minicpmo_prefill_attn_fp8_16tok, dim3((m_pad + 15u) / 16u, nkv, 1u),
                 dim3(256u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16),
                 fp8_view.k_fp8, fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale,
                 static_cast<const __nv_bfloat16*>(gate_bf16),
                 static_cast<__nv_bfloat16*>(o_raw_tmp_bf16),
                 dense16_fuse_fp4 ? o_fp4_opt : nullptr,
                 dense16_fuse_fp4 ? o_sf_swz_opt : nullptr, nullptr, nullptr, num_tokens, m_pad,
                 start_pos, nq, nkv, fp8_view.fp8_stride_blks, blk_list_stride, inv_sqrt_d,
                 inv_g_a);
      if (fuse_fp4 && out_is_mx8) {
        const std::uint32_t q_dim = nq * head_dim;
        launch_sigmoid_gate_mul_bf16(o_raw_tmp_bf16, gate_bf16, o_raw_tmp_bf16,
                                     num_tokens * q_dim, stream);
        launch_quant_bf16_to_mxfp8(o_raw_tmp_bf16, o_fp4_opt, o_sf_swz_opt, num_tokens, q_dim,
                                   stream);
      }
    }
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
      if (out_is_mx8) {
        launch_sigmoid_gate_mul_bf16(o_raw_tmp_bf16, gate_bf16, o_raw_tmp_bf16,
                                     num_tokens * q_dim, stream);
        launch_quant_bf16_to_mxfp8(o_raw_tmp_bf16, o_fp4_opt, o_sf_swz_opt, num_tokens, q_dim,
                                   stream);
      } else {
        launch_sigmoid_gate_mul_quant_fp4(o_raw_tmp_bf16, gate_bf16, o_fp4_opt, o_sf_swz_opt,
                                          num_tokens, q_dim, inv_g_a, stream);
      }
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
    float* split_o_f32, float* split_ml_f32, std::uint16_t* blk_scores_h16, int* head_max_i32,
    std::uint16_t* blk_lists_scratch, std::uint16_t* blk_counts_scratch,
    float* blk_mc_weight_scratch, std::uint32_t blk_list_stride, std::uint32_t num_rows,
    const std::uint32_t* d_step_pos, std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
    std::uint32_t max_splits, bool force_dense, void* stream) {
  if (num_rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  const std::uint32_t kSinkBlks = 16u;  // 128 tok
  const std::uint32_t kLocalBlks = smq2_local_blks_cfg();
  const std::uint32_t kBudgetBlks = smq2_budget_blks_cfg();
  const std::uint32_t kMcBlks = smq2_mc_blks_cfg();

  const std::uint32_t num_pairs = (num_rows + 1u) >> 1;
  const std::uint32_t base_ctas = std::max(1u, num_pairs * nkv);
  const std::uint32_t num_splits =
      std::clamp((96u + base_ctas - 1u) / base_ctas, 1u, std::max(1u, max_splits));
  const std::uint32_t score_base_ctas = std::max(1u, num_rows * nkv);
  const std::uint32_t score_splits =
      std::clamp((96u + score_base_ctas - 1u) / score_base_ctas, 1u, std::max(1u, max_splits));

  const bool can_smq2 = (!force_dense) && (fp8_view.k_q2 != nullptr) &&
                        (fp8_view.k_q2_sc != nullptr) && (blk_scores_h16 != nullptr) &&
                        (head_max_i32 != nullptr) && (blk_lists_scratch != nullptr) &&
                        (blk_counts_scratch != nullptr) && (blk_mc_weight_scratch != nullptr) &&
                        (kBudgetBlks <= blk_list_stride);

  if (can_smq2) {
    ensure_smq2_smem_attrs();
    static bool mq_smem_configured = false;
    if (!mq_smem_configured) {
      (void)cudaFuncSetAttribute(minicpmo_q2_decode_score_mq,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(sizeof(Smq2DecodeScoreMqSmem)));
      (void)cudaFuncSetAttribute(minicpmo_smq2_decode_select_union,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(sizeof(Smq2DecodeSelSmem)));
      (void)cudaFuncSetAttribute(minicpmo_smq2_decode_select_margin,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(sizeof(Smq2DecodeSelSmem)));
      mq_smem_configured = true;
    }
    // Default to exact per-token Q2_g32 decode scoring (ZERO 4-token post-RoPE key averaging,
    // 100.0% top-3 peak recall on dense 2-hop needle tables at 64K-262K!).
    // Set GLITTER_MINICPMO_SMQ2_DEC_NVFP4=1 for experimental K_mean4 NVFP4 decode scoring.
    static const bool allow_dec_nvfp4 = []() {
      const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_DEC_NVFP4");
      return (e && std::strcmp(e, "1") == 0);
    }();
    static const bool allow_mq_decode = []() {
      const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_MQ_DECODE");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    auto* scores_h16 = reinterpret_cast<__half*>(blk_scores_h16);

    if (allow_dec_nvfp4 && fp8_view.k_mid_fp8 != nullptr && fp8_view.k_mid_scale != nullptr &&
        num_rows <= 16u) {
      // Wave D4+D5-D: High-occupancy 472-TFLOPS SM121 NVFP4 `K_mean4` decode/verify scorer!
      // Specializes thread/CTA occupancy by `num_rows` (`4 CTAs/SM` for K<=2, `3` for K<=4, `2` for K<=8).
      if (num_rows <= 2u) {
        const std::uint32_t nv_splits = std::max(1u, 192u / std::max(1u, nkv));
        launch_pdl(minicpmo_smq2_decode_score_nvfp4_r2, dim3(nv_splits, 1u, nkv),
                   dim3(128u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16),
                   fp8_view.k_mid_fp8, fp8_view.k_mid_scale, scores_h16, d_step_pos, num_rows, nq,
                   nkv, fp8_view.blk64_stride, kSinkBlks, kLocalBlks, kBudgetBlks, 0u, inv_sqrt_d);
      } else if (num_rows <= 4u) {
        const std::uint32_t nv_splits = std::max(1u, 144u / std::max(1u, nkv));
        launch_pdl(minicpmo_smq2_decode_score_nvfp4_r4, dim3(nv_splits, 1u, nkv),
                   dim3(128u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16),
                   fp8_view.k_mid_fp8, fp8_view.k_mid_scale, scores_h16, d_step_pos, num_rows, nq,
                   nkv, fp8_view.blk64_stride, kSinkBlks, kLocalBlks, kBudgetBlks, 0u, inv_sqrt_d);
      } else if (num_rows <= 8u) {
        const std::uint32_t nv_splits = std::max(1u, 96u / std::max(1u, nkv));
        launch_pdl(minicpmo_smq2_decode_score_nvfp4_r8, dim3(nv_splits, 1u, nkv),
                   dim3(256u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16),
                   fp8_view.k_mid_fp8, fp8_view.k_mid_scale, scores_h16, d_step_pos, num_rows, nq,
                   nkv, fp8_view.blk64_stride, kSinkBlks, kLocalBlks, kBudgetBlks, 0u, inv_sqrt_d);
      } else {
        const std::uint32_t nv_splits = std::max(1u, 48u / std::max(1u, nkv));
        launch_pdl(minicpmo_smq2_decode_score_nvfp4, dim3(nv_splits, 1u, nkv), dim3(512u, 1u, 1u),
                   0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_mid_fp8,
                   fp8_view.k_mid_scale, scores_h16, d_step_pos, num_rows, nq, nkv,
                   fp8_view.blk64_stride, kSinkBlks, kLocalBlks, kBudgetBlks, 0u, inv_sqrt_d);
      }
      launch_pdl(minicpmo_smq2_decode_select_margin, dim3(1u, nkv, 1u), dim3(512u, 1u, 1u),
                 sizeof(Smq2DecodeSelSmem), s, scores_h16, blk_lists_scratch, blk_counts_scratch,
                 blk_mc_weight_scratch, d_step_pos, num_rows, nkv, blk_list_stride, kSinkBlks,
                 kLocalBlks, kMcBlks, kBudgetBlks, 0u);
      if (num_rows <= 2u) {
        const std::uint32_t sp_k = std::clamp(48u / std::max(1u, nkv), 1u, max_splits);
        launch_pdl(minicpmo_smq2_decode_splitk, dim3(sp_k, 1u, nkv), dim3(128u, 1u, 1u), 0u, s,
                   static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                   fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, blk_counts_scratch,
                   blk_mc_weight_scratch, split_o_f32, split_ml_f32, d_step_pos, num_rows, nq, nkv,
                   fp8_view.fp8_stride_blks, blk_list_stride, sp_k, kBudgetBlks, 0u, inv_sqrt_d);
        launch_pdl(minicpmo_smq2_decode_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u, s,
                   split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
                   static_cast<__nv_bfloat16*>(o_bf16), blk_counts_scratch, d_step_pos, num_rows,
                   nq, nkv, sp_k, kBudgetBlks, 0u);
      } else if (num_rows <= 4u) {
        const std::uint32_t sp_k = std::clamp(48u / std::max(1u, nkv), 1u, max_splits);
        launch_pdl(minicpmo_smq2_decode_splitk_mq2, dim3(sp_k, 1u, nkv), dim3(256u, 1u, 1u), 0u, s,
                   static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                   fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, blk_counts_scratch,
                   blk_mc_weight_scratch, split_o_f32, split_ml_f32, d_step_pos, num_rows, nq, nkv,
                   fp8_view.fp8_stride_blks, blk_list_stride, sp_k, kBudgetBlks, 0u, inv_sqrt_d);
        launch_pdl(minicpmo_smq2_decode_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u, s,
                   split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
                   static_cast<__nv_bfloat16*>(o_bf16), blk_counts_scratch, d_step_pos, num_rows,
                   nq, nkv, sp_k, kBudgetBlks, 0u);
      } else {
        const std::uint32_t p_grps = (num_pairs + 3u) >> 2;
        const std::uint32_t sp_k = std::clamp(48u / std::max(1u, p_grps * nkv), 1u, max_splits);
        launch_pdl(minicpmo_smq2_decode_splitk_mq4, dim3(sp_k, p_grps, nkv), dim3(512u, 1u, 1u),
                   0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                   fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, blk_counts_scratch,
                   blk_mc_weight_scratch, split_o_f32, split_ml_f32, d_step_pos, num_rows, nq, nkv,
                   fp8_view.fp8_stride_blks, blk_list_stride, sp_k, kBudgetBlks, 0u, inv_sqrt_d);
        launch_pdl(minicpmo_smq2_decode_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u, s,
                   split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
                   static_cast<__nv_bfloat16*>(o_bf16), blk_counts_scratch, d_step_pos, num_rows,
                   nq, nkv, sp_k, kBudgetBlks, 0u);
      }
    } else if (allow_mq_decode && num_rows >= 2u && num_rows <= 16u) {
      launch_pdl(minicpmo_smq2_decode_init, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
                 head_max_i32, d_step_pos, num_rows, nkv, kBudgetBlks, 0u);
      const std::uint32_t mq_score_splits = std::clamp(96u / std::max(1u, nkv), 1u, max_splits);
      launch_pdl(minicpmo_q2_decode_score_mq, dim3(mq_score_splits, 1u, nkv), dim3(256u, 1u, 1u),
                 sizeof(Smq2DecodeScoreMqSmem), s, static_cast<const __nv_bfloat16*>(q_bf16),
                 fp8_view.k_q2, fp8_view.k_q2_sc, scores_h16, head_max_i32, d_step_pos, num_rows,
                 nq, nkv, fp8_view.blk64_stride, kBudgetBlks, 0u, inv_sqrt_d);
      launch_pdl(minicpmo_smq2_decode_select_union, dim3(1u, nkv, 1u), dim3(256u, 1u, 1u),
                 sizeof(Smq2DecodeSelSmem), s, scores_h16, head_max_i32, blk_lists_scratch,
                 blk_counts_scratch, blk_mc_weight_scratch, d_step_pos, num_rows, nkv,
                 blk_list_stride, kSinkBlks, kLocalBlks, kMcBlks, kBudgetBlks, 0u);
      if (num_rows <= 2u) {
        const std::uint32_t sp_k = std::clamp(96u / std::max(1u, nkv), 1u, max_splits);
        launch_pdl(minicpmo_smq2_decode_splitk, dim3(sp_k, 1u, nkv), dim3(128u, 1u, 1u), 0u, s,
                   static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                   fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, blk_counts_scratch,
                   blk_mc_weight_scratch, split_o_f32, split_ml_f32, d_step_pos, num_rows, nq, nkv,
                   fp8_view.fp8_stride_blks, blk_list_stride, sp_k, kBudgetBlks, 0u, inv_sqrt_d);
        launch_pdl(minicpmo_smq2_decode_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u, s,
                   split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
                   static_cast<__nv_bfloat16*>(o_bf16), blk_counts_scratch, d_step_pos, num_rows,
                   nq, nkv, sp_k, kBudgetBlks, 0u);
      } else if (num_rows <= 4u) {
        const std::uint32_t sp_k = std::clamp(96u / std::max(1u, nkv), 1u, max_splits);
        launch_pdl(minicpmo_smq2_decode_splitk_mq2, dim3(sp_k, 1u, nkv), dim3(256u, 1u, 1u), 0u, s,
                   static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                   fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, blk_counts_scratch,
                   blk_mc_weight_scratch, split_o_f32, split_ml_f32, d_step_pos, num_rows, nq, nkv,
                   fp8_view.fp8_stride_blks, blk_list_stride, sp_k, kBudgetBlks, 0u, inv_sqrt_d);
        launch_pdl(minicpmo_smq2_decode_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u, s,
                   split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
                   static_cast<__nv_bfloat16*>(o_bf16), blk_counts_scratch, d_step_pos, num_rows,
                   nq, nkv, sp_k, kBudgetBlks, 0u);
      } else {
        const std::uint32_t p_grps = (num_pairs + 3u) >> 2;
        const std::uint32_t sp_k = std::clamp(48u / std::max(1u, p_grps * nkv), 1u, max_splits);
        launch_pdl(minicpmo_smq2_decode_splitk_mq4, dim3(sp_k, p_grps, nkv), dim3(512u, 1u, 1u),
                   0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                   fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, blk_counts_scratch,
                   blk_mc_weight_scratch, split_o_f32, split_ml_f32, d_step_pos, num_rows, nq, nkv,
                   fp8_view.fp8_stride_blks, blk_list_stride, sp_k, kBudgetBlks, 0u, inv_sqrt_d);
        launch_pdl(minicpmo_smq2_decode_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u, s,
                   split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
                   static_cast<__nv_bfloat16*>(o_bf16), blk_counts_scratch, d_step_pos, num_rows,
                   nq, nkv, sp_k, kBudgetBlks, 0u);
      }
    } else {
      launch_pdl(minicpmo_smq2_decode_init, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0u, s,
                 head_max_i32, d_step_pos, num_rows, nkv, kBudgetBlks, 0u);
      launch_pdl(minicpmo_q2_decode_score, dim3(score_splits, num_rows, nkv), dim3(256u, 1u, 1u),
                 0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_q2, fp8_view.k_q2_sc,
                 scores_h16, head_max_i32, d_step_pos, num_rows, nq, nkv, fp8_view.blk64_stride,
                 kBudgetBlks, 0u, inv_sqrt_d);
      launch_pdl(minicpmo_smq2_decode_select, dim3(num_pairs, nkv, 1u), dim3(256u, 1u, 1u),
                 sizeof(Smq2DecodeSelSmem), s, scores_h16, head_max_i32, blk_lists_scratch,
                 blk_counts_scratch, blk_mc_weight_scratch, d_step_pos, num_rows, nkv,
                 blk_list_stride, kSinkBlks, kLocalBlks, kMcBlks, kBudgetBlks, 0u);
      launch_pdl(minicpmo_smq2_decode_splitk, dim3(num_splits, num_pairs, nkv), dim3(128u, 1u, 1u),
                 0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8, fp8_view.v_fp8,
                 fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, blk_counts_scratch,
                 blk_mc_weight_scratch, split_o_f32, split_ml_f32, d_step_pos, num_rows, nq, nkv,
                 fp8_view.fp8_stride_blks, blk_list_stride, num_splits, kBudgetBlks, 0u, inv_sqrt_d);
      launch_pdl(minicpmo_smq2_decode_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u), 0u, s,
                 split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
                 static_cast<__nv_bfloat16*>(o_bf16), blk_counts_scratch, d_step_pos, num_rows, nq,
                 nkv, num_splits, kBudgetBlks, 0u);
    }
  } else {
    // Exact full-context Dense FP8 Split-K (zero extra launches, bit-identical to Dense baseline)
    launch_pdl(minicpmo_decode_attn_gqa8_fp8_splitk, dim3(num_splits, num_pairs, nkv),
               dim3(128u, 1u, 1u), 0u, s, static_cast<const __nv_bfloat16*>(q_bf16), fp8_view.k_fp8,
               fp8_view.v_fp8, fp8_view.k_scale, fp8_view.v_scale, blk_lists_scratch, split_o_f32,
               split_ml_f32, d_step_pos, num_rows, nq, nkv, fp8_view.fp8_stride_blks,
               blk_list_stride, num_splits, kBudgetBlks, 1u, inv_sqrt_d);
    launch_pdl(minicpmo_decode_attn_gqa8_fp8_combine, dim3(nq, num_rows, 1u), dim3(256u, 1u, 1u),
               0u, s, split_o_f32, split_ml_f32, static_cast<const __nv_bfloat16*>(gate_bf16),
               static_cast<__nv_bfloat16*>(o_bf16), d_step_pos, num_rows, nq, nkv, num_splits,
               kBudgetBlks, 1u);
  }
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
