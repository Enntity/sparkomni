// SPDX-License-Identifier: Apache-2.0
#include "kernels_minicpmo.hpp"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <mutex>

#ifndef QDF_REPEAT
#define QDF_REPEAT 2
#endif

#include "kernels/gdn_ba_gates_prefill.cu"
#include "kernels/gdn_chunk_tc.cu"
#include "kernels/gdn_chunk_tc_dv128.cu"
#include "kernels/minicpmo_gdn_decode_fuse.cu"

namespace glitter::minicpmo {
namespace {

void ensure_gdn_smem_attr() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(gdn_chunk_tc_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         gdn_chunk_tc::SMEM);
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_bf16h,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_f32h,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_bf16h_uc,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_f32h_uc,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_bf16h_fast,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_f32h_fast,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_bf16h_hm_i8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_bf16h_hm_zi8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_bf16h_mx8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_bf16h_hm_bf16_mx8,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
    cudaFuncSetAttribute(gdn_chunk_tc_dv128_megafused_bf16h_hm_bf16,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(gdn_dv128::Smem)));
  });
}

constexpr std::uint32_t kGdnConvTileT = 16u;

__global__ void gdn_prefill_conv1d_silu_2d_kernel(const __nv_bfloat16* __restrict__ qkv_in,
                                                  __nv_bfloat16* __restrict__ qkv_out,
                                                  const __nv_bfloat16* __restrict__ conv_w,
                                                  const float* __restrict__ conv_state,
                                                  std::uint32_t num_tokens,
                                                  std::uint32_t conv_dim,
                                                  std::uint32_t in_stride) {
  atlas_pdl_enter();
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const std::uint32_t t0 = blockIdx.y * kGdnConvTileT;
  if (t0 >= num_tokens) return;
  const std::uint32_t t1 = min(num_tokens, t0 + kGdnConvTileT);

  const float* st = conv_state + static_cast<std::size_t>(c) * 4u;
  const __nv_bfloat16* cw = conv_w + static_cast<std::size_t>(c) * 4u;
  const float w0 = __bfloat162float(cw[0]);
  const float w1 = __bfloat162float(cw[1]);
  const float w2 = __bfloat162float(cw[2]);
  const float w3 = __bfloat162float(cw[3]);

  auto fetch = [&](int idx) -> float {
    if (idx >= 0) return __bfloat162float(qkv_in[static_cast<std::size_t>(idx) * in_stride + c]);
    return st[4 + idx];
  };

  float win1 = fetch(static_cast<int>(t0) - 3);
  float win2 = fetch(static_cast<int>(t0) - 2);
  float win3 = fetch(static_cast<int>(t0) - 1);

  for (std::uint32_t t = t0; t < t1; ++t) {
    const float win0 = win1;
    win1 = win2;
    win2 = win3;
    win3 = __bfloat162float(qkv_in[static_cast<std::size_t>(t) * in_stride + c]);
    const float acc = win0 * w0 + win1 * w1 + win2 * w2 + win3 * w3;
    const float sig = 1.0f / (1.0f + __expf(-acc));
    qkv_out[static_cast<std::size_t>(t) * conv_dim + c] = __float2bfloat16_rn(acc * sig);
  }
}

__global__ void gdn_prefill_conv_state_update_kernel(const __nv_bfloat16* __restrict__ qkv_in,
                                                     float* __restrict__ conv_state,
                                                     std::uint32_t num_tokens,
                                                     std::uint32_t conv_dim,
                                                     std::uint32_t in_stride) {
  atlas_pdl_enter();
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  float* st = conv_state + static_cast<std::size_t>(c) * 4u;
  const float old1 = st[1], old2 = st[2], old3 = st[3];
  auto fetch = [&](int idx) -> float {
    if (idx >= 0) return __bfloat162float(qkv_in[static_cast<std::size_t>(idx) * in_stride + c]);
    if (idx == -3) return old1;
    if (idx == -2) return old2;
    return old3;
  };
  const int base = static_cast<int>(num_tokens) - 4;
  st[0] = fetch(base + 0);
  st[1] = fetch(base + 1);
  st[2] = fetch(base + 2);
  st[3] = fetch(base + 3);
}

__global__ void gdn_prefill_conv_state_at_hm_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_hm_bf16, float* __restrict__ conv_state,
    std::uint32_t num_tokens, std::uint32_t ckpt_len, std::uint32_t conv_dim) {
  atlas_pdl_enter();
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  float* st = conv_state + static_cast<std::size_t>(c) * 4u;
  const std::uint32_t h = c >> 7;
  const std::uint32_t col = c & 127u;
  const int base = static_cast<int>(ckpt_len) - 4;
  for (int k = 0; k < 4; ++k) {
    const std::size_t row =
        static_cast<std::size_t>(h) * num_tokens + static_cast<std::size_t>(base + k);
    st[k] = __bfloat162float(qkv_hm_bf16[row * 128u + col]);
  }
}

__global__ void gdn_prefill_conv_state_update_hm_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_hm_bf16, float* __restrict__ conv_state,
    std::uint32_t num_tokens, std::uint32_t conv_dim) {
  atlas_pdl_enter();
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  float* st = conv_state + static_cast<std::size_t>(c) * 4u;
  const float old1 = st[1], old2 = st[2], old3 = st[3];
  const std::uint32_t h = c >> 7;
  const std::uint32_t col = c & 127u;
  auto fetch = [&](int idx) -> float {
    if (idx >= 0) {
      const std::size_t row =
          static_cast<std::size_t>(h) * num_tokens + static_cast<std::size_t>(idx);
      return __bfloat162float(qkv_hm_bf16[row * 128u + col]);
    }
    if (idx == -3) return old1;
    if (idx == -2) return old2;
    return old3;
  };
  const int base = static_cast<int>(num_tokens) - 4;
  st[0] = fetch(base + 0);
  st[1] = fetch(base + 1);
  st[2] = fetch(base + 2);
  st[3] = fetch(base + 3);
}

__global__ void gdn_prefill_conv_state_update_hm_i8_kernel(
    const signed char* __restrict__ qkvz_q, const __half* __restrict__ qkvz_sc,
    float* __restrict__ conv_state, std::uint32_t num_tokens, std::uint32_t conv_dim) {
  atlas_pdl_enter();
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  float* st = conv_state + static_cast<std::size_t>(c) * 4u;
  const float old1 = st[1], old2 = st[2], old3 = st[3];
  const std::uint32_t h = c >> 7;
  const std::uint32_t col = c & 127u;
  const std::uint32_t g16 = col >> 4;
  auto fetch = [&](int idx) -> float {
    if (idx >= 0) {
      const std::size_t row =
          static_cast<std::size_t>(h) * num_tokens + static_cast<std::size_t>(idx);
      const float sc = __half2float(qkvz_sc[row * 8u + g16]);
      return static_cast<float>(qkvz_q[row * 128u + col]) * sc;
    }
    if (idx == -3) return old1;
    if (idx == -2) return old2;
    return old3;
  };
  const int base = static_cast<int>(num_tokens) - 4;
  st[0] = fetch(base + 0);
  st[1] = fetch(base + 1);
  st[2] = fetch(base + 2);
  st[3] = fetch(base + 3);
}

// Fused multi-row (`num_rows <= 16`) BA GEMV + interleaved `[K, 2 * nv]` (gate | beta).
__global__ void gdn_ba_gates_verify_kernel(const __nv_bfloat16* __restrict__ ba_in,
                                           const __nv_bfloat16* __restrict__ ba_w,
                                           const float* __restrict__ a_log,
                                           const float* __restrict__ dt_bias,
                                           float* __restrict__ gates_interleaved,
                                           std::uint32_t num_rows, std::uint32_t num_k_heads,
                                           std::uint32_t num_v_heads, std::uint32_t hidden_size) {
  atlas_pdl_enter();
  const std::uint32_t bid = blockIdx.x;
  const std::uint32_t vh = bid >> 1;
  const std::uint32_t is_alpha = bid & 1u;
  if (vh >= num_v_heads) return;

  const std::uint32_t vpg = num_v_heads / num_k_heads;
  const std::uint32_t group = vh / vpg;
  const std::uint32_t within = vh % vpg;
  const std::uint32_t w_row = group * 2u * vpg + (is_alpha ? vpg : 0u) + within;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t k_vec = hidden_size / 8u;

  const auto* w_vec =
      reinterpret_cast<const uint4*>(ba_w + static_cast<std::size_t>(w_row) * hidden_size);
  const auto* a_vec = reinterpret_cast<const uint4*>(ba_in);

  float acc[16];
#pragma unroll
  for (std::uint32_t r = 0u; r < 16u; ++r) acc[r] = 0.0f;

  for (std::uint32_t kv = tid; kv < k_vec; kv += 128u) {
    const uint4 wraw = w_vec[kv];
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    float2 wf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
    for (std::uint32_t r = 0u; r < num_rows; ++r) {
      const uint4 araw = a_vec[static_cast<std::size_t>(r) * k_vec + kv];
      const auto* ap = reinterpret_cast<const __nv_bfloat162*>(&araw);
      float s = acc[r];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 af = __bfloat1622float2(ap[j]);
        s = fmaf(af.x, wf[j].x, s);
        s = fmaf(af.y, wf[j].y, s);
      }
      acc[r] = s;
    }
  }

  __shared__ float s_red[4][16];
  for (std::uint32_t r = 0u; r < num_rows; ++r) {
    float s = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    if (lane == 0u) s_red[warp][r] = s;
  }
  __syncthreads();

  if (tid < num_rows) {
    const std::uint32_t r = tid;
    const float res = s_red[0][r] + s_red[1][r] + s_red[2][r] + s_red[3][r];
    float* dst = gates_interleaved + static_cast<std::size_t>(r) * (2u * num_v_heads);
    if (!is_alpha) {
      dst[num_v_heads + vh] = 1.0f / (1.0f + __expf(-res));
    } else {
      const float a_val = __expf(fminf(a_log[vh], 20.0f));
      const float dt = __logf(1.0f + __expf(fminf(res + dt_bias[vh], 20.0f)));
      dst[vh] = __expf(-a_val * dt);
    }
  }
}

__global__ void gdn_h_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                         float* __restrict__ dst, std::uint32_t n_vec4) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const uint2 raw = reinterpret_cast<const uint2*>(src)[i];
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  reinterpret_cast<float4*>(dst)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

__global__ void gdn_h_f32_to_bf16_kernel(const float* __restrict__ src,
                                         __nv_bfloat16* __restrict__ dst, std::uint32_t n_vec4) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const float4 v = reinterpret_cast<const float4*>(src)[i];
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&b0);
  out.y = *reinterpret_cast<const unsigned int*>(&b1);
  reinterpret_cast<uint2*>(dst)[i] = out;
}

}  // namespace

void launch_gdn_convert_h_bf16_to_f32(const void* h_bf16, float* h_f32, std::uint32_t num_elems,
                                      void* stream) {
  const std::uint32_t n4 = num_elems >> 2;
  gdn_h_bf16_to_f32_kernel<<<(n4 + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(h_bf16), h_f32, n4);
}

void launch_gdn_convert_h_f32_to_bf16(const float* h_f32, void* h_bf16, std::uint32_t num_elems,
                                      void* stream) {
  const std::uint32_t n4 = num_elems >> 2;
  gdn_h_f32_to_bf16_kernel<<<(n4 + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      h_f32, static_cast<__nv_bfloat16*>(h_bf16), n4);
}

void launch_gdn_prefill(void* h_state, bool h_is_bf16, float* h_f32_tmp, float* conv_state,
                        const void* qkvz_in_bf16, void* qkv_conv_bf16, const void* conv_w_bf16,
                        const void* ba_in_bf16, const void* ba_w_bf16, const float* a_log_f32,
                        const float* dt_bias_f32, float* gate_beta_f32, const void* z_gate_bf16,
                        const void* norm_w_bf16, void* gdn_raw_out_bf16, void* out_bf16_opt,
                        std::uint8_t* out_fp4_opt, std::uint8_t* out_sf_swz_opt, float inv_g_a,
                        std::uint32_t num_tokens, std::uint32_t num_k_heads,
                        std::uint32_t num_v_heads, std::uint32_t hidden_size,
                        std::uint32_t head_dim, float l2_eps, float norm_eps, void* stream,
                        const std::uint8_t* ba_a_fp4_opt, const std::uint8_t* ba_a_sf_swz_opt,
                        float ba_a_g_scale, const void* qkvz_hm_i8_sc_opt,
                        const void* hm_z_q_opt, bool out_is_mx8, bool ba_is_mx8, void* ckpt_h_opt, float* ckpt_conv_opt, std::uint32_t ckpt_len) {
  if (num_tokens == 0u) return;
  (void)l2_eps;
  ensure_gdn_smem_attr();
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t key_dim = num_k_heads * head_dim;
  const std::uint32_t val_dim = num_v_heads * head_dim;
  const std::uint32_t conv_dim = 2u * key_dim + val_dim;
  const std::uint32_t qkvz_stride = conv_dim + val_dim;
  const std::uint32_t vpg = num_v_heads / num_k_heads;

  static const bool use_gdn_v2 = []() -> bool {
    const char* e = std::getenv("GLITTER_MINICPMO_GDN_V2");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  static const int gdn_supd_mode = []() -> int {
    const char* em = std::getenv("GLITTER_MINICPMO_GDN_SUPD_MODE");
    if (em && *em) {
      const int v = std::atoi(em);
      if (v >= 0 && v <= 2) return v;
    }
    const char* e1 = std::getenv("GLITTER_MINICPMO_GDN_SUPD_BF16");
    const char* e2 = std::getenv("GLITTER_MINICPMO_GDN_FAST");
    if ((e1 && std::strcmp(e1, "1") == 0) || (e2 && std::strcmp(e2, "1") == 0)) return 2;
    return 0;  // Default: exact 3-MMA HILO (ablate mode 1 = 2-MMA UC_ONLY via env on QGate!)
  }();

  const bool fuse_fp4 = (out_fp4_opt != nullptr && out_sf_swz_opt != nullptr);
  const bool use_v2_path = use_gdn_v2 && head_dim == 128u && num_v_heads == 32u &&
                           (num_v_heads % num_k_heads == 0u) &&
                           (fuse_fp4 || out_bf16_opt != nullptr);

  // 1. Tensor-Core BA gates prefill -> interleaved `[T, 2 * nv]` (g_log or gate | beta)
  //    Direct `g_log` on the megafused DV=128 path skips expf here AND logf in dv128!
  //    NVFP4-input path reads already-quantized `d_act_fp4_` + `d_act_sf_swz_` (18 vs 64 MB/L)!
  {
    const std::uint32_t N_ba = 2u * num_v_heads;
    if (use_v2_path && ba_a_fp4_opt != nullptr && ba_a_sf_swz_opt != nullptr &&
        (N_ba % 64u == 0u) && (hidden_size % 64u == 0u)) {
      dim3 grid(N_ba / 64u, (num_tokens + 63u) / 64u, 1u);
      if (ba_is_mx8) {
        pdl_launch(gdn_ba_gates_prefill_mxfp8_64x64_glog, grid, dim3(128), 0, s, ba_a_fp4_opt,
                   ba_a_sf_swz_opt, static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32,
                   dt_bias_f32, gate_beta_f32, num_tokens, N_ba, hidden_size, N_ba, num_v_heads, vpg);
      } else {
        pdl_launch(gdn_ba_gates_prefill_nvfp4_64x64_glog, grid, dim3(128), 0, s, ba_a_fp4_opt,
                   ba_a_sf_swz_opt, static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32,
                   dt_bias_f32, gate_beta_f32, num_tokens, N_ba, hidden_size, N_ba, num_v_heads, vpg,
                   ba_a_g_scale);
      }
    } else if (N_ba % 64u == 0u && num_tokens >= 1024u) {
      dim3 grid(N_ba / 64u, (num_tokens + 63u) / 64u, 1u);
      pdl_launch(use_v2_path ? gdn_ba_gates_prefill_64x64_glog : gdn_ba_gates_prefill_64x64, grid,
                 dim3(128), 0, s, static_cast<const __nv_bfloat16*>(ba_in_bf16),
                 static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32,
                 gate_beta_f32, num_tokens, N_ba, hidden_size, hidden_size, N_ba, num_v_heads, vpg);
    } else if (N_ba % 64u == 0u && num_tokens >= 128u) {
      dim3 grid(N_ba / 64u, (num_tokens + 31u) / 32u, 1u);
      pdl_launch(use_v2_path ? gdn_ba_gates_prefill_32x64_glog : gdn_ba_gates_prefill_32x64, grid,
                 dim3(128), 0, s, static_cast<const __nv_bfloat16*>(ba_in_bf16),
                 static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32,
                 gate_beta_f32, num_tokens, N_ba, hidden_size, hidden_size, N_ba, num_v_heads, vpg);
    } else {
      dim3 grid(N_ba / 32u, (num_tokens + 15u) / 16u, 1u);
      pdl_launch(use_v2_path ? gdn_ba_gates_prefill_small_glog : gdn_ba_gates_prefill_small, grid,
                 dim3(128), 0, s, static_cast<const __nv_bfloat16*>(ba_in_bf16),
                 static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32,
                 gate_beta_f32, num_tokens, N_ba, hidden_size, hidden_size, N_ba, num_v_heads, vpg);
    }
  }

  // 2-4. Mega-fused DV=128 (32 CTAs = 1 wave, 512 thr) GDN prefill:
  //      Fuses conv1d+SiLU + chunked WY TC + gated RMSNorm(w*silu(z)) + NVFP4 128x4 swz!
  (void)z_gate_bf16;
  if (use_v2_path) {
    const std::uint32_t m_pad = fuse_fp4 ? ((num_tokens + 127u) & ~127u) : num_tokens;
    dim3 grid(1u, num_v_heads, 1u);
    const std::size_t smem_bytes = sizeof(gdn_dv128::Smem);
    if (h_is_bf16 && fuse_fp4 && hm_z_q_opt != nullptr && qkvz_hm_i8_sc_opt == nullptr &&
        gdn_supd_mode == 0) {
      pdl_launch(out_is_mx8 ? gdn_chunk_tc_dv128_megafused_bf16h_hm_bf16_mx8
                            : gdn_chunk_tc_dv128_megafused_bf16h_hm_bf16,
                 grid, dim3(512), smem_bytes, s,
                 h_state, conv_state, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
                 static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                 gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                 static_cast<__nv_bfloat16*>(gdn_raw_out_bf16), out_fp4_opt, out_sf_swz_opt,
                 num_tokens, m_pad, num_k_heads, num_v_heads, 128u, 2u * num_v_heads, norm_eps,
                 inv_g_a, ckpt_h_opt, ckpt_len);
      if (ckpt_conv_opt != nullptr && ckpt_len >= 4u && ckpt_len < num_tokens) {
        pdl_launch(gdn_prefill_conv_state_at_hm_bf16_kernel, dim3((conv_dim + 255u) / 256u),
                   dim3(256), 0, s, static_cast<const __nv_bfloat16*>(qkvz_in_bf16), ckpt_conv_opt,
                   num_tokens, ckpt_len, conv_dim);
      }
      pdl_launch(gdn_prefill_conv_state_update_hm_bf16_kernel, dim3((conv_dim + 255u) / 256u),
                 dim3(256), 0, s, static_cast<const __nv_bfloat16*>(qkvz_in_bf16), conv_state,
                 num_tokens, conv_dim);
      return;
    }
    if (h_is_bf16 && fuse_fp4 && hm_z_q_opt != nullptr && qkvz_hm_i8_sc_opt != nullptr &&
        gdn_supd_mode == 0) {
      pdl_launch(gdn_chunk_tc_dv128_megafused_bf16h_hm_zi8, grid, dim3(512), smem_bytes, s,
                 h_state, conv_state, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
                 static_cast<const signed char*>(hm_z_q_opt),
                 static_cast<const __half*>(qkvz_hm_i8_sc_opt),
                 static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                 gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                 out_fp4_opt, out_sf_swz_opt, num_tokens, m_pad, num_k_heads, num_v_heads,
                 2u * num_v_heads, norm_eps, inv_g_a);
      pdl_launch(gdn_prefill_conv_state_update_hm_bf16_kernel, dim3((conv_dim + 255u) / 256u),
                 dim3(256), 0, s, static_cast<const __nv_bfloat16*>(qkvz_in_bf16), conv_state,
                 num_tokens, conv_dim);
      return;
    }
    if (h_is_bf16 && fuse_fp4 && qkvz_hm_i8_sc_opt != nullptr && gdn_supd_mode == 0) {
      pdl_launch(gdn_chunk_tc_dv128_megafused_bf16h_hm_i8, grid, dim3(512), smem_bytes, s, h_state,
                 conv_state, static_cast<const signed char*>(qkvz_in_bf16),
                 static_cast<const __half*>(qkvz_hm_i8_sc_opt),
                 static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                 gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                 out_fp4_opt, out_sf_swz_opt, num_tokens, m_pad, num_k_heads, num_v_heads,
                 2u * num_v_heads, norm_eps, inv_g_a);
      pdl_launch(gdn_prefill_conv_state_update_hm_i8_kernel, dim3((conv_dim + 255u) / 256u),
                 dim3(256), 0, s, static_cast<const signed char*>(qkvz_in_bf16),
                 static_cast<const __half*>(qkvz_hm_i8_sc_opt), conv_state, num_tokens, conv_dim);
      return;
    }
    if (h_is_bf16) {
      if (gdn_supd_mode == 2) {
        pdl_launch(gdn_chunk_tc_dv128_megafused_bf16h_fast, grid, dim3(512), smem_bytes, s, h_state,
                   conv_state, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
                   static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                   gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                   static_cast<__nv_bfloat16*>(gdn_raw_out_bf16),
                   fuse_fp4 ? out_fp4_opt : nullptr, fuse_fp4 ? out_sf_swz_opt : nullptr,
                   num_tokens, m_pad, num_k_heads, num_v_heads, qkvz_stride, 2u * num_v_heads,
                   norm_eps, inv_g_a, ckpt_h_opt, ckpt_len);
      } else if (gdn_supd_mode == 1) {
        pdl_launch(gdn_chunk_tc_dv128_megafused_bf16h_uc, grid, dim3(512), smem_bytes, s, h_state,
                   conv_state, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
                   static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                   gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                   static_cast<__nv_bfloat16*>(gdn_raw_out_bf16),
                   fuse_fp4 ? out_fp4_opt : nullptr, fuse_fp4 ? out_sf_swz_opt : nullptr,
                   num_tokens, m_pad, num_k_heads, num_v_heads, qkvz_stride, 2u * num_v_heads,
                   norm_eps, inv_g_a, ckpt_h_opt, ckpt_len);
      } else {
        pdl_launch((fuse_fp4 && out_is_mx8) ? gdn_chunk_tc_dv128_megafused_bf16h_mx8
                                            : gdn_chunk_tc_dv128_megafused_bf16h, grid, dim3(512), smem_bytes, s, h_state,
                   conv_state, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
                   static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                   gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                   static_cast<__nv_bfloat16*>(gdn_raw_out_bf16),
                   fuse_fp4 ? out_fp4_opt : nullptr, fuse_fp4 ? out_sf_swz_opt : nullptr,
                   num_tokens, m_pad, num_k_heads, num_v_heads, qkvz_stride, 2u * num_v_heads,
                   norm_eps, inv_g_a, ckpt_h_opt, ckpt_len);
      }
    } else {
      if (gdn_supd_mode == 2) {
        pdl_launch(gdn_chunk_tc_dv128_megafused_f32h_fast, grid, dim3(512), smem_bytes, s, h_state,
                   conv_state, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
                   static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                   gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                   static_cast<__nv_bfloat16*>(gdn_raw_out_bf16),
                   fuse_fp4 ? out_fp4_opt : nullptr, fuse_fp4 ? out_sf_swz_opt : nullptr,
                   num_tokens, m_pad, num_k_heads, num_v_heads, qkvz_stride, 2u * num_v_heads,
                   norm_eps, inv_g_a, ckpt_h_opt, ckpt_len);
      } else if (gdn_supd_mode == 1) {
        pdl_launch(gdn_chunk_tc_dv128_megafused_f32h_uc, grid, dim3(512), smem_bytes, s, h_state,
                   conv_state, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
                   static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                   gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                   static_cast<__nv_bfloat16*>(gdn_raw_out_bf16),
                   fuse_fp4 ? out_fp4_opt : nullptr, fuse_fp4 ? out_sf_swz_opt : nullptr,
                   num_tokens, m_pad, num_k_heads, num_v_heads, qkvz_stride, 2u * num_v_heads,
                   norm_eps, inv_g_a, ckpt_h_opt, ckpt_len);
      } else {
        pdl_launch(gdn_chunk_tc_dv128_megafused_f32h, grid, dim3(512), smem_bytes, s, h_state,
                   conv_state, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
                   static_cast<const __nv_bfloat16*>(conv_w_bf16), gate_beta_f32,
                   gate_beta_f32 + num_v_heads, static_cast<const __nv_bfloat16*>(norm_w_bf16),
                   static_cast<__nv_bfloat16*>(gdn_raw_out_bf16),
                   fuse_fp4 ? out_fp4_opt : nullptr, fuse_fp4 ? out_sf_swz_opt : nullptr,
                   num_tokens, m_pad, num_k_heads, num_v_heads, qkvz_stride, 2u * num_v_heads,
                   norm_eps, inv_g_a, ckpt_h_opt, ckpt_len);
      }
    }
    if (ckpt_conv_opt != nullptr && ckpt_len >= 4u && ckpt_len < num_tokens) {
      pdl_launch(gdn_prefill_conv_state_update_kernel, dim3((conv_dim + 255u) / 256u), dim3(256),
                 0, s, static_cast<const __nv_bfloat16*>(qkvz_in_bf16), ckpt_conv_opt, ckpt_len,
                 conv_dim, qkvz_stride);
    }
    pdl_launch(gdn_prefill_conv_state_update_kernel, dim3((conv_dim + 255u) / 256u), dim3(256), 0,
               s, static_cast<const __nv_bfloat16*>(qkvz_in_bf16), conv_state, num_tokens, conv_dim,
               qkvz_stride);
    if (!fuse_fp4 && out_bf16_opt != nullptr) {
      const auto* z_strided = static_cast<const __nv_bfloat16*>(qkvz_in_bf16) + conv_dim;
      launch_gdn_gated_rms_silu_bf16(gdn_raw_out_bf16, z_strided, qkvz_stride, norm_w_bf16,
                                     out_bf16_opt, num_tokens, num_v_heads, head_dim, norm_eps,
                                     stream);
    }
    return;
  }

  // Fallback path (legacy DV=64 + separate conv1d + gated RMSNorm)
  {
    const std::uint32_t ty = (num_tokens + kGdnConvTileT - 1u) / kGdnConvTileT;
    pdl_launch(gdn_prefill_conv1d_silu_2d_kernel, dim3((conv_dim + 255u) / 256u, ty, 1u), dim3(256),
               0, s, static_cast<const __nv_bfloat16*>(qkvz_in_bf16),
               static_cast<__nv_bfloat16*>(qkv_conv_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16), conv_state, num_tokens, conv_dim,
               qkvz_stride);
    pdl_launch(gdn_prefill_conv_state_update_kernel, dim3((conv_dim + 255u) / 256u), dim3(256), 0,
               s, static_cast<const __nv_bfloat16*>(qkvz_in_bf16), conv_state, num_tokens, conv_dim,
               qkvz_stride);

    const std::uint32_t h_elems = num_v_heads * head_dim * head_dim;
    float* h_work = static_cast<float*>(h_state);
    if (h_is_bf16) {
      launch_gdn_convert_h_bf16_to_f32(h_state, h_f32_tmp, h_elems, stream);
      h_work = h_f32_tmp;
    }
    {
      const auto* qkv = static_cast<const __nv_bfloat16*>(qkv_conv_bf16);
      dim3 grid(head_dim / 64u, num_v_heads, 1u);
      pdl_launch(gdn_chunk_tc_prefill, grid, dim3(256), gdn_chunk_tc::SMEM, s, h_work, qkv,
                 qkv + key_dim, qkv + 2u * key_dim, gate_beta_f32, gate_beta_f32 + num_v_heads,
                 static_cast<__nv_bfloat16*>(gdn_raw_out_bf16), 1u, num_tokens, num_k_heads,
                 num_v_heads, conv_dim, conv_dim, 2u * num_v_heads, 0u,
                 static_cast<const int*>(nullptr), 0u, static_cast<const float* const*>(nullptr));
    }
    if (h_is_bf16) {
      launch_gdn_convert_h_f32_to_bf16(h_f32_tmp, h_state, h_elems, stream);
    }
  }

  const auto* z_strided = static_cast<const __nv_bfloat16*>(qkvz_in_bf16) + conv_dim;
  if (fuse_fp4) {
    launch_gdn_gated_rms_silu_quant_fp4(gdn_raw_out_bf16, z_strided, qkvz_stride, norm_w_bf16,
                                        out_fp4_opt, out_sf_swz_opt, num_tokens, num_v_heads,
                                        head_dim, norm_eps, inv_g_a, stream);
  } else if (out_bf16_opt != nullptr) {
    launch_gdn_gated_rms_silu_bf16(gdn_raw_out_bf16, z_strided, qkvz_stride, norm_w_bf16,
                                   out_bf16_opt, num_tokens, num_v_heads, head_dim, norm_eps,
                                   stream);
  }
}

void launch_gdn_decode_fused(void* h_state, bool h_is_bf16, float* conv_state,
                             const void* qkv_bf16, const void* conv_w_bf16, const void* ba_in_bf16,
                             const void* ba_w_bf16, const float* a_log_f32,
                             const float* dt_bias_f32, float* gate_out_f32, float* beta_out_f32,
                             const void* z_gate_bf16, const void* norm_w_bf16, void* out_bf16,
                             std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                             std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                             float norm_eps, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  static const bool allow_c4 = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_GDN_C4");
    return (e && std::strcmp(e, "1") == 0);
  }();
  if (h_is_bf16) {
    if (allow_c4 && head_dim == 128u && num_v_heads == num_k_heads * QDF_REPEAT) {
      pdl_launch(qwen4exp_gdn_decode_fused_bf16_c4, dim3(num_v_heads * 4u), dim3(128u), 0, s,
                 static_cast<__nv_bfloat16*>(h_state), conv_state,
                 static_cast<const __nv_bfloat16*>(qkv_bf16),
                 static_cast<const __nv_bfloat16*>(conv_w_bf16),
                 static_cast<const __nv_bfloat16*>(ba_in_bf16),
                 static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gate_out_f32,
                 beta_out_f32, static_cast<const __nv_bfloat16*>(z_gate_bf16),
                 static_cast<const __nv_bfloat16*>(norm_w_bf16),
                 static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
                 head_dim, l2_eps, norm_eps);
      return;
    }
    pdl_launch(qwen4exp_gdn_decode_fused_bf16, dim3(num_v_heads), dim3(256u), 0, s,
               static_cast<__nv_bfloat16*>(h_state), conv_state,
               static_cast<const __nv_bfloat16*>(qkv_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16),
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gate_out_f32,
               beta_out_f32, static_cast<const __nv_bfloat16*>(z_gate_bf16),
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
               head_dim, l2_eps, norm_eps);
  } else {
    pdl_launch(qwen4exp_gdn_decode_fused, dim3(num_v_heads), dim3(QDF_D), 0, s,
               static_cast<float*>(h_state), conv_state,
               static_cast<const __nv_bfloat16*>(qkv_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16),
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gate_out_f32,
               beta_out_f32, static_cast<const __nv_bfloat16*>(z_gate_bf16),
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
               head_dim, l2_eps, norm_eps);
  }
}

void launch_gdn_decode_batched(void* const* h_states, bool h_is_bf16, float* const* conv_states,
                               std::uint32_t num_seqs, const void* qkvz_bf16,
                               std::uint32_t qkvz_stride, const void* conv_w_bf16,
                               const void* ba_in_bf16, const void* ba_w_bf16,
                               const float* a_log_f32, const float* dt_bias_f32,
                               float* gates_f32, const void* norm_w_bf16, void* out_bf16,
                               std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                               std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                               float norm_eps, void* stream) {
  if (num_seqs == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t n = std::min<std::uint32_t>(num_seqs, QDF_ROWS_MAX);
  if (h_is_bf16) {
    QdfRowStatesBf16 st{};
    for (std::uint32_t i = 0u; i < n; ++i) {
      st.h[i] = static_cast<__nv_bfloat16*>(h_states[i]);
      st.conv[i] = conv_states[i];
    }
    pdl_launch(qwen4exp_gdn_decode_fused_rows_bf16, dim3(num_v_heads, n, 1u), dim3(256u), 0, s,
               st, static_cast<const __nv_bfloat16*>(qkvz_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16),
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gates_f32,
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
               head_dim, qkvz_stride, l2_eps, norm_eps);
  } else {
    QdfRowStates st{};
    for (std::uint32_t i = 0u; i < n; ++i) {
      st.h[i] = static_cast<float*>(h_states[i]);
      st.conv[i] = conv_states[i];
    }
    pdl_launch(qwen4exp_gdn_decode_fused_rows, dim3(num_v_heads, n, 1u), dim3(QDF_D), 0, s, st,
               static_cast<const __nv_bfloat16*>(qkvz_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16),
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gates_f32,
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
               head_dim, qkvz_stride, l2_eps, norm_eps);
  }
}

void launch_gdn_verify_defer(void* h_state, bool h_is_bf16, float* conv_state, void* stage_qkv_bf16,
                             float* stage_gb_f32, const void* qkvz_bf16, std::uint32_t qkvz_stride,
                             const void* conv_w_bf16, const void* ba_in_bf16, const void* ba_w_bf16,
                             const float* a_log_f32, const float* dt_bias_f32, float* gates_f32,
                             const void* norm_w_bf16, void* out_bf16, std::uint32_t num_rows,
                             std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                             std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                             float norm_eps, void* stream,
                             const std::uint32_t* d_fuse_pending_commit) {
  if (num_rows == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  QdfDeferRows desc{};
  desc.seq[0].h = h_state;
  desc.seq[0].conv = conv_state;
  desc.seq[0].stage_qkv = static_cast<__nv_bfloat16*>(stage_qkv_bf16);
  desc.seq[0].stage_gb = stage_gb_f32;
  desc.seq[0].row0 = 0u;
  desc.seq[0].k = num_rows;
  desc.seq[0].fuse_n = d_fuse_pending_commit;

  static const bool allow_c4 = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_GDN_C4");
    return (e && std::strcmp(e, "1") == 0);
  }();
  if (h_is_bf16) {
    if (allow_c4 && head_dim == 128u && num_v_heads == num_k_heads * QDF_REPEAT) {
      pdl_launch(qwen4exp_gdn_verify_defer_rows_bf16_c4, dim3(num_v_heads * 4u, 1u, 1u), dim3(128u),
                 0, s, desc, static_cast<const __nv_bfloat16*>(qkvz_bf16),
                 static_cast<const __nv_bfloat16*>(conv_w_bf16),
                 static_cast<const __nv_bfloat16*>(ba_in_bf16),
                 static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32,
                 static_cast<const __nv_bfloat16*>(norm_w_bf16),
                 static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
                 head_dim, qkvz_stride, l2_eps, norm_eps);
      return;
    }
    pdl_launch(qwen4exp_gdn_verify_defer_rows_bf16, dim3(num_v_heads, 1u, 1u), dim3(256u), 0, s,
               desc, static_cast<const __nv_bfloat16*>(qkvz_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16),
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32,
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, hidden_size,
               head_dim, qkvz_stride, l2_eps, norm_eps);
  } else {
    pdl_launch(gdn_ba_gates_verify_kernel, dim3(2u * num_v_heads), dim3(128), 0, s,
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gates_f32,
               num_rows, num_k_heads, num_v_heads, hidden_size);
    pdl_launch(qwen4exp_gdn_verify_defer_rows, dim3(num_v_heads, 1u, 1u), dim3(QDF_D), 0, s, desc,
               static_cast<const __nv_bfloat16*>(qkvz_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16), gates_f32,
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, head_dim,
               qkvz_stride, l2_eps, norm_eps);
  }
}

void launch_gdn_commit_all_layers(const GdnCommitLayerDesc* layers, std::uint32_t num_layers,
                                  bool h_is_bf16, std::uint32_t accepted_tokens,
                                  std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                                  std::uint32_t head_dim, float l2_eps, void* stream) {
  if (num_layers == 0u || accepted_tokens == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  QdfCommitLayers tbl{};
  const std::uint32_t n = std::min<std::uint32_t>(num_layers, QDF_COMMIT_LAYERS);
  for (std::uint32_t i = 0u; i < n; ++i) {
    tbl.layer[i].h = layers[i].h;
    tbl.layer[i].conv = layers[i].conv;
    tbl.layer[i].stage_qkv = static_cast<const __nv_bfloat16*>(layers[i].stage_qkv);
    tbl.layer[i].stage_gb = layers[i].stage_gb;
    tbl.layer[i].conv_w = static_cast<const __nv_bfloat16*>(layers[i].conv_w);
  }
  if (h_is_bf16) {
    pdl_launch(qwen4exp_gdn_commit_layers_bf16, dim3(num_v_heads, n, 1u), dim3(256u), 0, s, tbl,
               accepted_tokens, num_k_heads, num_v_heads, head_dim, l2_eps);
  } else {
    pdl_launch(qwen4exp_gdn_commit_layers, dim3(num_v_heads, n, 1u), dim3(QDF_D), 0, s, tbl,
               accepted_tokens, num_k_heads, num_v_heads, head_dim, l2_eps);
  }
}

}  // namespace glitter::minicpmo
