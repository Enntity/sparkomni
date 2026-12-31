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
#include "kernels/minicpmo_gdn_decode_fuse.cu"

namespace glitter::minicpmo {
namespace {

void ensure_gdn_smem_attr() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(gdn_chunk_tc_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         gdn_chunk_tc::SMEM);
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
                        std::uint32_t head_dim, float l2_eps, float norm_eps, void* stream) {
  if (num_tokens == 0u) return;
  (void)l2_eps;
  ensure_gdn_smem_attr();
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t key_dim = num_k_heads * head_dim;
  const std::uint32_t val_dim = num_v_heads * head_dim;
  const std::uint32_t conv_dim = 2u * key_dim + val_dim;
  const std::uint32_t qkvz_stride = conv_dim + val_dim;
  const std::uint32_t vpg = num_v_heads / num_k_heads;

  // 1. 2D-parallel conv1d + SiLU reading QKV from fused `[T, conv_dim + val_dim]`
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
  }

  // 2. Tensor-Core BA gates prefill -> interleaved `[T, 2 * nv]` (gate | beta)
  {
    const std::uint32_t N_ba = 2u * num_v_heads;
    dim3 grid(N_ba / 32u, (num_tokens + 15u) / 16u, 1u);
    pdl_launch(gdn_ba_gates_prefill_small, grid, dim3(128), 0, s,
               static_cast<const __nv_bfloat16*>(ba_in_bf16),
               static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gate_beta_f32,
               num_tokens, N_ba, hidden_size, hidden_size, N_ba, num_v_heads, vpg);
  }

  // 3. Fused 64-token single-CTA Tensor-Core GDN chunk prefill!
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
               num_v_heads, conv_dim, conv_dim, 2u * num_v_heads, 0u, static_cast<const int*>(nullptr),
               0u, static_cast<const float* const*>(nullptr));
  }
  if (h_is_bf16) {
    launch_gdn_convert_h_f32_to_bf16(h_f32_tmp, h_state, h_elems, stream);
  }

  // 4. Directly read strided Z from fused `qkvz_in_bf16 + conv_dim` (zero extra copy!) and run
  //    Qwen3.5 `w * silu(z)` gated RMSNorm + optional fused NVFP4 swizzled quant!
  (void)z_gate_bf16;
  const auto* z_strided = static_cast<const __nv_bfloat16*>(qkvz_in_bf16) + conv_dim;
  if (out_fp4_opt != nullptr && out_sf_swz_opt != nullptr) {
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
  if (h_is_bf16) {
    pdl_launch(qwen4exp_gdn_decode_fused_bf16, dim3(num_v_heads), dim3(QDF_D), 0, s,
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
    pdl_launch(qwen4exp_gdn_decode_fused_rows_bf16, dim3(num_v_heads, n, 1u), dim3(QDF_D), 0, s,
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
  pdl_launch(gdn_ba_gates_verify_kernel, dim3(2u * num_v_heads), dim3(128), 0, s,
             static_cast<const __nv_bfloat16*>(ba_in_bf16),
             static_cast<const __nv_bfloat16*>(ba_w_bf16), a_log_f32, dt_bias_f32, gates_f32,
             num_rows, num_k_heads, num_v_heads, hidden_size);

  QdfDeferRows desc{};
  desc.seq[0].h = h_state;
  desc.seq[0].conv = conv_state;
  desc.seq[0].stage_qkv = static_cast<__nv_bfloat16*>(stage_qkv_bf16);
  desc.seq[0].stage_gb = stage_gb_f32;
  desc.seq[0].row0 = 0u;
  desc.seq[0].k = num_rows;
  desc.seq[0].fuse_n = d_fuse_pending_commit;

  if (h_is_bf16) {
    pdl_launch(qwen4exp_gdn_verify_defer_rows_bf16, dim3(num_v_heads, 1u, 1u), dim3(QDF_D), 0, s,
               desc, static_cast<const __nv_bfloat16*>(qkvz_bf16),
               static_cast<const __nv_bfloat16*>(conv_w_bf16), gates_f32,
               static_cast<const __nv_bfloat16*>(norm_w_bf16),
               static_cast<__nv_bfloat16*>(out_bf16), num_k_heads, num_v_heads, head_dim,
               qkvz_stride, l2_eps, norm_eps);
  } else {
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
    pdl_launch(qwen4exp_gdn_commit_layers_bf16, dim3(num_v_heads, n, 1u), dim3(QDF_D), 0, s, tbl,
               accepted_tokens, num_k_heads, num_v_heads, head_dim, l2_eps);
  } else {
    pdl_launch(qwen4exp_gdn_commit_layers, dim3(num_v_heads, n, 1u), dim3(QDF_D), 0, s, tbl,
               accepted_tokens, num_k_heads, num_v_heads, head_dim, l2_eps);
  }
}

}  // namespace glitter::minicpmo
