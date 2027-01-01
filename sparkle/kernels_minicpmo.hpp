// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace glitter::minicpmo {

struct TopKEntry {
  float val;
  std::uint32_t idx;
};

struct ExactLogprobRow {
  float lse;
  float target_logprob;
  float max_val;
  std::uint32_t target_rank;
  std::uint32_t max_id;
  std::uint32_t pad;
};

struct Nvfp4LinearView {
  const std::uint8_t* q{nullptr};      // [N, K/2] packed E2M1
  const std::uint8_t* s{nullptr};      // [N, K/16] row-major UE4M3 scales (for skinny_w4a16)
  const std::uint8_t* s_swz{nullptr};  // cuBLASLt 128x4 swizzled UE4M3 scales (for W4A4 prefill)
  float s2{1.0f};                      // Global weight scale_2
  const void* bf16{nullptr};           // Optional BF16 fallback when dense_dtype == bf16
  const std::uint8_t* mx8_q{nullptr};  // Optional MXFP8 E4M3 [N, K]
  const std::uint8_t* mx8_sc{nullptr};     // Optional MXFP8 UE8M0 [N, K/32]
  const std::uint8_t* mx8_sc_swz{nullptr}; // Optional cuBLASLt 128x4 swizzled UE8M0 scales
  std::uint32_t N{0};
  std::uint32_t K{0};
};

struct MoeRoutedLayerPtrs {
  const std::uint64_t* gate_q_ptrs{nullptr};   // [256] device pointers
  const std::uint64_t* gate_sc_ptrs{nullptr};  // [256]
  const float* gate_s2{nullptr};               // [256]
  const float* gate_alpha{nullptr};            // [256] weight_scale_2 / g1 (W4A4)
  const std::uint64_t* up_q_ptrs{nullptr};
  const std::uint64_t* up_sc_ptrs{nullptr};
  const float* up_s2{nullptr};
  const float* up_alpha{nullptr};
  const std::uint64_t* down_q_ptrs{nullptr};
  const std::uint64_t* down_sc_ptrs{nullptr};
  const float* down_s2{nullptr};
  const float* down_alpha{nullptr};
  const float* act_gscale{nullptr};            // [256] g2[e] for W4A4
  float input_g1{1.0f};
};

struct GdnCommitLayerDesc {
  void* h{nullptr};                    // [nv, 128, 128] BF16 or FP32
  float* conv{nullptr};                // [conv_dim, 4] FP32
  const void* stage_qkv{nullptr};      // [kmax, conv_dim] BF16
  const float* stage_gb{nullptr};      // [kmax, 2 * nv] FP32
  const void* conv_w{nullptr};         // [conv_dim, 4] BF16
};

inline std::size_t nvfp4_swz_scale_bytes(std::uint32_t rows, std::uint32_t K) noexcept {
  const std::size_t r_pad = (static_cast<std::size_t>(rows) + 127u) & ~std::size_t(127u);
  const std::size_t k_blks = static_cast<std::size_t>(K) >> 4;
  const std::size_t k_pad = (k_blks + 3u) & ~std::size_t(3u);
  return r_pad * k_pad;
}

// ── Projections, Norms, NVFP4 Quantizers, LM Head (`kernels_proj.cu`) ────────

void launch_embed_gather(const std::uint32_t* d_tok_ids, const void* embed_w_bf16,
                         void* out_bf16, std::uint32_t num_tokens, std::uint32_t hidden_size,
                         std::uint32_t vocab_size, void* stream);

void launch_embed_gather_multimodal(const std::uint32_t* d_tok_ids, const void* embed_w_bf16,
                                    const void* mm_feats_bf16, const std::int32_t* d_mm_map,
                                    void* out_bf16, std::uint32_t num_tokens,
                                    std::uint32_t hidden_size, std::uint32_t vocab_size,
                                    void* stream);

/// Qwen3.5 offset-from-1 RMSNorm: `out = x * rsqrt(mean(x^2) + eps) * (1.0 + w)`.
void launch_rms_norm_offset(const void* x_bf16, const void* w_bf16, void* out_bf16,
                            std::uint32_t rows, std::uint32_t dim, float eps, void* stream);

/// Fused `hidden += src; normed = rms_norm_offset(hidden, w)`.
void launch_residual_add_rms_norm_offset(void* hidden_bf16, const void* src_bf16,
                                         const void* w_bf16, void* normed_out_bf16,
                                         std::uint32_t rows, std::uint32_t dim, float eps,
                                         void* stream);

/// Fused `hidden += src; normed = rms_norm_offset(hidden, w)` + NVFP4 block-16 quant & 128x4 swz!
/// Optional `sf_linear_opt` (`[rows, dim/16]` row-major UE4M3) avoids redundant MoE input quant!
void launch_residual_add_rms_norm_offset_quant_fp4(
    void* hidden_bf16, const void* src_bf16, const void* w_bf16, void* normed_bf16_opt,
    std::uint8_t* q_out, std::uint8_t* sf_swz_out, std::uint32_t rows, std::uint32_t dim,
    float eps, float inv_g_a, void* stream, std::uint8_t* sf_linear_opt = nullptr,
    const void* shared_gate_w_opt = nullptr, float* shared_gate_scale_out = nullptr,
    std::uint8_t* normed_fp8_opt = nullptr, float* normed_fp8_sc_opt = nullptr,
    std::uint8_t* mx8_q_opt = nullptr, std::uint8_t* mx8_sc_swz_opt = nullptr);

/// One-time load-time row-wise BF16 -> FP8 E4M3 quantization (`[rows, cols]` + `[rows]` scales).
void launch_quant_bf16_to_fp8_rowwise(const void* src_bf16, std::uint8_t* dst_fp8,
                                      float* dst_row_scales, std::uint32_t rows,
                                      std::uint32_t cols, void* stream);

/// One-time load-time per-row-s2 BF16 -> NVFP4 quantization (`[rows, cols/2]`, `[rows, cols/16]`, `[rows]`).
void launch_quant_bf16_to_nvfp4_rowwise(const void* src_bf16, std::uint8_t* dst_q,
                                        std::uint8_t* dst_s, float* dst_row_s2,
                                        std::uint32_t rows, std::uint32_t cols, void* stream);

/// Coalesced warp-row BF16 -> NVFP4 + 128x4 swizzled scales (for cuBLASLt W4A4 prefill).
void launch_quant_fp4_swz_tiled(const void* x_bf16, std::uint8_t* q_out, std::uint8_t* s_swz_out,
                                std::uint32_t rows, std::uint32_t K, float inv_g_a, void* stream);

/// One-time load-time swizzle of row-major `[rows, K/16]` UE4M3 scales into cuBLASLt 128x4 tiles.
void launch_swizzle_nvfp4_scales(const std::uint8_t* src_rowmajor, std::uint8_t* dst_swz,
                                 std::uint32_t rows, std::uint32_t K, void* stream);

/// Fused GDN gated RMSNorm (`w * silu(z)`) + NVFP4 quant + 128x4 swizzle (prefill).
/// Reads Z from `z_gate_bf16 + row * z_row_stride` (supports direct strided fused QKVZ!).
void launch_gdn_gated_rms_silu_quant_fp4(const void* gdn_raw_bf16, const void* z_gate_bf16,
                                         std::uint32_t z_row_stride, const void* norm_w_bf16,
                                         std::uint8_t* q_out, std::uint8_t* sf_swz_out,
                                         std::uint32_t rows, std::uint32_t nv, std::uint32_t hd,
                                         float eps, float inv_g_a, void* stream);

/// Fused GDN gated RMSNorm (`w * silu(z)`) -> BF16 (prefill fallback / BF16 dense path).
void launch_gdn_gated_rms_silu_bf16(const void* gdn_raw_bf16, const void* z_gate_bf16,
                                    std::uint32_t z_row_stride, const void* norm_w_bf16,
                                    void* out_bf16, std::uint32_t rows, std::uint32_t nv,
                                    std::uint32_t hd, float eps, void* stream);

/// Fused FullAttn `O * sigmoid(gate)` + NVFP4 quant + 128x4 swizzle (prefill).
void launch_sigmoid_gate_mul_quant_fp4(const void* attn_bf16, const void* gate_bf16,
                                       std::uint8_t* q_out, std::uint8_t* sf_swz_out,
                                       std::uint32_t rows, std::uint32_t dim, float inv_g_a,
                                       void* stream);

/// Fused FullAttn `O * sigmoid(gate)` -> BF16.
void launch_sigmoid_gate_mul_bf16(const void* attn_bf16, const void* gate_bf16, void* out_bf16,
                                  std::uint32_t total_elems, void* stream);

/// Fused Shared-Expert `silu(gate) * up` + NVFP4 quant + 128x4 swizzle (prefill).
void launch_silu_mul_quant_fp4(const void* gate_bf16, const void* up_bf16, std::uint8_t* q_out,
                               std::uint8_t* sf_swz_out, std::uint32_t rows, std::uint32_t I,
                               float inv_g_a, void* stream);

/// Fused Shared-Expert `silu(gate * scale_g) * (up * scale_u)` from packed `[rows, 2*I]` -> NVFP4 + swz.
void launch_silu_mul_packed_quant_fp4(const void* gate_up_bf16, std::uint8_t* q_out,
                                      std::uint8_t* sf_swz_out, std::uint32_t rows,
                                      std::uint32_t I, float scale_g, float scale_u, float inv_g_a,
                                      void* stream);

/// SM121 cuBLASLt NVFP4 W4A4 GEMM (`out[M, N] = act_fp4[M, K] @ w_fp4[N, K]^T * alpha`).
[[nodiscard]] bool launch_cublaslt_nvfp4_gemm(const std::uint8_t* act_fp4,
                                              const std::uint8_t* act_sf_swz,
                                              const std::uint8_t* w_fp4,
                                              const std::uint8_t* w_sf_swz, float alpha,
                                              void* out_bf16, std::uint32_t M, std::uint32_t N,
                                              std::uint32_t K, void* stream,
                                              float beta_in = 0.0f,
                                              void* tune_out_opt = nullptr);

/// Unified high-speed dense linear dispatch:
///   - `M <= 32` & NVFP4: Wave 5E-9 zero-spill `skinny_w4a16_fast` (~238 GB/s)
///   - `M > 32`  & NVFP4: pre-quantized `act_fp4/act_sf_swz` -> SM121 cuBLASLt W4A4 (~350+ TFLOPS)
///   - BF16 fallback: `bf16_gemv_m32` (`.ca`, M <= 32) or cuBLASLt BF16 GEMM (M > 32)
/// Wave P6-6 streaming 2-CTA/SM dense W4A4 GEMM (`128x4` swizzled scales, `st.global.cs`).
void launch_dense_w4a4_streaming_bf16(const std::uint8_t* a_fp4, const std::uint8_t* a_sf_swz,
                                      float a_g_scale, const Nvfp4LinearView& w, void* out_bf16,
                                      std::uint32_t M, bool add_resid, void* stream);

void launch_quant_bf16_to_mxfp8(const void* x_bf16, std::uint8_t* q_out, std::uint8_t* sc_out,
                                std::uint32_t rows, std::uint32_t K, void* stream);

void launch_rms_norm_offset_quant_mxfp8(const void* x_bf16, const void* w_bf16,
                                        void* normed_bf16_opt, std::uint8_t* mx8_q_out,
                                        std::uint8_t* mx8_sc_out, std::uint32_t rows,
                                        std::uint32_t dim, float eps, void* stream);

bool launch_cublaslt_mxfp8_gemm(const std::uint8_t* act_q, const std::uint8_t* act_sc_swz,
                                const std::uint8_t* w_q, const std::uint8_t* w_sc_swz,
                                void* out_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                                void* stream, float beta = 0.0f, void* tune_out_opt = nullptr);

void launch_silu_mul_packed_quant_mxfp8_lin(const void* gu_bf16, std::uint8_t* q_out,
                                            std::uint8_t* sc_lin_out, std::uint32_t rows,
                                            std::uint32_t I, void* stream);

void launch_moe_sh_down_mxfp8_int8_g16(const std::uint8_t* act_q, const std::uint8_t* act_sc_lin,
                                       const Nvfp4LinearView& sh_down,
                                       const float* precomp_sh_scale_opt, void* sh_out_int8_buf,
                                       std::uint32_t M, void* stream);

void launch_silu_mul_packed_quant_mxfp8_swz(const void* gu_bf16, std::uint8_t* q_out,
                                            std::uint8_t* sc_swz_out, std::uint32_t rows,
                                            std::uint32_t I, void* stream);

/// Wave P6-6 Head-Major INT8-g16 `gdn_qkvz` W4A4 GEMM (`[N/128, M, 128]` int8 + `[N/128, M, 8]` fp16).
void launch_gdn_qkvz_w4a4_hm_i8(const std::uint8_t* a_fp4, const std::uint8_t* a_sf_swz,
                                float a_g_scale, const Nvfp4LinearView& w, void* out_q_i8,
                                void* out_sc_f16, std::uint32_t M, void* stream);

/// Wave P6-7 Exact Head-Major BF16 QKV (`[64, M, 128]`) + INT8-g16 Z (`[32, M, 128]` + `[32, M, 8]` fp16).
void launch_gdn_qkvz_w4a4_hm_qkv_bf16_z_i8(const std::uint8_t* a_fp4,
                                           const std::uint8_t* a_sf_swz, float a_g_scale,
                                           const Nvfp4LinearView& w, void* out_qkv_bf16,
                                           void* out_z_q_i8, void* out_z_sc_f16, std::uint32_t M,
                                           std::uint32_t qkv_heads, void* stream);

void launch_dense_linear(const void* a_bf16, const std::uint8_t* a_fp4_opt,
                         const std::uint8_t* a_sf_swz_opt, float a_g_scale,
                         const Nvfp4LinearView& w, void* out_bf16, std::uint32_t M,
                         std::uint8_t* scratch_fp4, std::uint8_t* scratch_sf_swz, void* stream,
                         float beta = 0.0f, void* tune_out_opt = nullptr);

/// Wave D1: Wave-balanced `gdn_o`/`attn_o` (N=2048, K=4096) + fused `hidden += out` + offset RMSNorm (`M <= 16`).
void launch_dense_o_resid_norm_decode(const void* a_bf16, const Nvfp4LinearView& w,
                                      void* partials_scratch, void* hidden_inout_bf16,
                                      const void* norm_w_bf16, void* normed_out_bf16,
                                      std::uint32_t* done_cnt, std::uint32_t M, float eps,
                                      void* stream);

/// Wave D5-B: Wave-balanced Split-K fused DSpark `o` (K=2048, SK=2), `down` (K=6144, SK=6),
/// and `fc` (K=10240, SK=5, no resid) + plain Qwen3 RMSNorm (`w`, NOT `1+w`) for `M <= 16`.
void launch_dspark_linear_plain_norm_decode(const void* a_bf16, const Nvfp4LinearView& w,
                                            void* partials_scratch, void* hidden_inout_opt,
                                            const void* norm_w_bf16, void* normed_out_bf16,
                                            std::uint32_t* done_cnt, std::uint32_t M, float eps,
                                            void* stream);

/// Wave 5E-9 fused SwiGLU NVFP4 decode (`M <= 32`): `out = silu(A @ gate^T) * (A @ up^T)`.
void launch_nvfp4_swiglu_decode(const void* a_bf16, const Nvfp4LinearView& gate_w,
                                const Nvfp4LinearView& up_w, void* out_bf16, std::uint32_t M,
                                void* stream);

/// BF16 matrix multiply (cuBLASLt / `bf16_gemv_m32` `.ca` for M <= 32).
void launch_bf16_linear(const void* a_bf16, const void* w_bf16, void* c_bf16, std::uint32_t M,
                        std::uint32_t N, std::uint32_t K, void* stream);

/// BF16 -> FP32 matrix multiply (router logits `[M, 256]`).
void launch_bf16_linear_f32(const void* a_bf16, const void* w_bf16, float* c_f32, std::uint32_t M,
                            std::uint32_t N, std::uint32_t K, void* stream);

/// Per-row FP8 E4M3 linear (`fp8_gemv_m32` `.ca` for M <= 32).
void launch_fp8_linear(const void* a_bf16, const std::uint8_t* w_fp8, const float* row_scales,
                       void* out_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                       void* stream);

/// Wave 5E-8 Q2-screened exact LM head (`~0.55 ms` for 248K vocab, 0-ULP vs exact BF16/FP8).
void launch_lm_head_q2_build(const void* w_ptr, const float* row_scales_opt, bool is_fp8,
                             std::uint32_t* codes_out, void* scales_h2_out, std::uint32_t N,
                             std::uint32_t K, void* stream);

void launch_lm_head_q2_exact(const void* x_bf16, const std::uint32_t* codes, const void* scales_h2,
                             const void* exact_w, const float* exact_row_scales_opt,
                             bool exact_is_fp8, void* out_bf16, int* row_max_buf,
                             std::uint32_t* cand_count_buf, std::uint32_t* cand_ids_buf,
                             std::uint32_t rows, std::uint32_t N, std::uint32_t K,
                             std::uint32_t pitch, void* stream,
                             const std::uint32_t* d_suppress_tok = nullptr,
                             bool per_row_suppress = false);

/// Wave D8-C direct candidate Top-K over `lm_head_q2_exact`'s refined candidates (`<= 2048` L2-hot
/// logits/row, kills 3 launches + 4-16 MB full-vocab rescan in `topk_fast_max`/`collect`!).
void launch_lm_head_q2_cand_topk(const void* logits_bf16, const std::uint32_t* cand_count_buf,
                                 const std::uint32_t* cand_ids_buf, TopKEntry* topk_out,
                                 std::uint32_t num_rows, std::uint32_t pitch, std::uint32_t k,
                                 const std::uint32_t* d_suppress_tok, void* stream,
                                 bool per_row_suppress = false);

/// Multi-row CUDA-graph-safe GPU Top-K over `[num_rows, vocab_size]` BF16 logits.
/// When `per_row_suppress` is true, `d_suppress_tok[row]` suppresses row `row`; otherwise
/// `d_suppress_tok[0]` applies only to row 0 (for DSpark verify).
void launch_gpu_topk_multi_devsuppress(const void* logits_bf16, TopKEntry* block_scratch,
                                       TopKEntry* topk_out, std::uint32_t num_rows,
                                       std::uint32_t vocab_size, std::uint32_t k,
                                       const std::uint32_t* d_suppress_tok, void* stream,
                                       bool per_row_suppress = false);

/// Exact FP32 log-sum-exp, target-token log-probability, 1-based rank, and argmax over
/// `[num_rows, vocab_size]` BF16 logits (`d_target_ids` may be nullptr to compute only `lse`/max).
void launch_exact_logprobs_bf16(const void* logits_bf16, const std::uint32_t* d_target_ids,
                                ExactLogprobRow* d_out, std::uint32_t num_rows,
                                std::uint32_t vocab_size, void* stream);

/// Load-time timed cuBLASLt pre-tuning for NVFP4 W4A4 and BF16->F32 shapes.
void prepare_cublaslt_nvfp4_shapes(const std::pair<std::uint32_t, std::uint32_t>* nk_shapes,
                                   std::size_t num_shapes, std::uint32_t ref_m, void* stream);
void prepare_cublaslt_bf16_f32_shapes(const std::pair<std::uint32_t, std::uint32_t>* nk_shapes,
                                      std::size_t num_shapes, std::uint32_t ref_m, void* stream);

// ── Gated DeltaNet (`kernels_gdn.cu`) ────────────────────────────────────────

void launch_gdn_prefill(void* h_state, bool h_is_bf16, float* h_f32_tmp, float* conv_state,
                        const void* qkv_in_bf16, void* qkv_conv_bf16, const void* conv_w_bf16,
                        const void* ba_in_bf16, const void* ba_w_bf16, const float* a_log_f32,
                        const float* dt_bias_f32, float* gate_beta_f32, const void* z_gate_bf16,
                        const void* norm_w_bf16, void* gdn_raw_out_bf16, void* out_bf16_opt,
                        std::uint8_t* out_fp4_opt, std::uint8_t* out_sf_swz_opt, float inv_g_a,
                        std::uint32_t num_tokens, std::uint32_t num_k_heads,
                        std::uint32_t num_v_heads, std::uint32_t hidden_size,
                        std::uint32_t head_dim, float l2_eps, float norm_eps, void* stream,
                        const std::uint8_t* ba_a_fp4_opt = nullptr,
                        const std::uint8_t* ba_a_sf_swz_opt = nullptr, float ba_a_g_scale = 1.0f,
                        const void* qkvz_hm_i8_sc_opt = nullptr,
                        const void* hm_z_q_opt = nullptr, bool out_is_mx8 = false,
                        bool ba_is_mx8 = false, void* ckpt_h_opt = nullptr,
                        float* ckpt_conv_opt = nullptr, std::uint32_t ckpt_len = 0u);

void launch_gdn_decode_fused(void* h_state, bool h_is_bf16, float* conv_state,
                             const void* qkv_bf16, const void* conv_w_bf16, const void* ba_in_bf16,
                             const void* ba_w_bf16, const float* a_log_f32,
                             const float* dt_bias_f32, float* gate_out_f32, float* beta_out_f32,
                             const void* z_gate_bf16, const void* norm_w_bf16, void* out_bf16,
                             std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                             std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                             float norm_eps, void* stream);

/// Batched single-token GDN decode across `num_seqs` (`<= 16`) independent sequences in one launch!
void launch_gdn_decode_batched(void* const* h_states, bool h_is_bf16, float* const* conv_states,
                               std::uint32_t num_seqs, const void* qkvz_bf16,
                               std::uint32_t qkvz_stride, const void* conv_w_bf16,
                               const void* ba_in_bf16, const void* ba_w_bf16,
                               const float* a_log_f32, const float* dt_bias_f32,
                               float* gates_f32, const void* norm_w_bf16, void* out_bf16,
                               std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                               std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                               float norm_eps, void* stream);

void launch_gdn_verify_defer(void* h_state, bool h_is_bf16, float* conv_state, void* stage_qkv_bf16,
                             float* stage_gb_f32, const void* qkvz_bf16, std::uint32_t qkvz_stride,
                             const void* conv_w_bf16, const void* ba_in_bf16, const void* ba_w_bf16,
                             const float* a_log_f32, const float* dt_bias_f32, float* gates_f32,
                             const void* norm_w_bf16, void* out_bf16, std::uint32_t num_rows,
                             std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                             std::uint32_t hidden_size, std::uint32_t head_dim, float l2_eps,
                             float norm_eps, void* stream,
                             const std::uint32_t* d_fuse_pending_commit = nullptr);

void launch_gdn_commit_all_layers(const GdnCommitLayerDesc* layers, std::uint32_t num_layers,
                                  bool h_is_bf16, std::uint32_t accepted_tokens,
                                  std::uint32_t num_k_heads, std::uint32_t num_v_heads,
                                  std::uint32_t head_dim, float l2_eps, void* stream);

void launch_gdn_convert_h_bf16_to_f32(const void* h_bf16, float* h_f32, std::uint32_t num_elems,
                                      void* stream);
void launch_gdn_convert_h_f32_to_bf16(const float* h_f32, void* h_bf16, std::uint32_t num_elems,
                                      void* stream);

// ── Full Attention (`kernels_attn.cu`) ───────────────────────────────────────

/// Persistent per-bank FP8 KV shadow + Stratified Multipole Q2 (`SMQ2-8`) index:
///   - `k_q2` / `k_q2_sc`: per-token 2-bit key index (32-dim groups, FP8 E4M3 scales) for decode
///   - `k_mid_fp8` / `k_mid_scale`: 4-token FP8 key summaries (`K_mean4`) for Tensor-Core prefill
struct AttnFp8BankLayerView {
  std::uint8_t* k_fp8{nullptr};       // [nkv, max_ctx_pad64, 256]
  std::uint32_t* v_fp8{nullptr};      // [nkv, max_ctx_pad64 / 4, 256]
  float* k_scale{nullptr};            // [nkv, max_ctx_pad64]
  float* v_scale{nullptr};            // [nkv, max_ctx_pad64]
  std::uint32_t* k_q2{nullptr};       // [nkv, max_ctx_pad64 / 32, 8, 32] warp-coalesced 2-bit Q2_g32
  std::uint8_t* k_q2_sc{nullptr};     // [nkv, max_ctx_pad64 / 32, 8, 32] FP8 E4M3 group scales
  std::uint8_t* k_mid_fp8{nullptr};   // [nkv, max_ctx_pad64 / 4, 256] FP8 K_mean4 summaries
  float* k_mid_scale{nullptr};        // [nkv, max_ctx_pad64 / 4] K_mean4 per-block scale
  std::uint32_t fp8_stride_blks{0};   // max_ctx_pad64 / 4
  std::uint32_t blk64_stride{0};      // max_ctx_pad64 / 4 (= fp8_stride_blks)
};

/// Fused QKV split + offset-1 Q/K RMSNorm + 3D canvas interleaved mRoPE (rot=64) + KV cache write
/// (+ optional inline persistent FP8 KV shadow & Q2_g32 / K_mean4 index update for decode/verify).
/// When `pos_t == nullptr`, uses 1D linear positions `start_pos + tok` (or `*d_step_pos + tok`).
void launch_attn_qkv_norm_mrope_cache(
    const void* qkv_bf16, const void* q_norm_w, const void* k_norm_w, const std::uint32_t* pos_t,
    const std::uint32_t* pos_h, const std::uint32_t* pos_w, std::uint32_t start_pos,
    const std::uint32_t* d_step_pos, void* q_out_bf16, void* gate_out_bf16, void* k_cache_bf16,
    void* v_cache_bf16, std::uint32_t num_tokens, std::uint32_t nq, std::uint32_t nkv,
    std::uint32_t head_dim, std::uint32_t rotary_dim, float theta, float eps, void* stream,
    const AttnFp8BankLayerView* fp8_opt = nullptr, std::uint8_t* q_fp8_opt = nullptr,
    float* q_sc_opt = nullptr);

/// Sync any unquantized BF16 KV tail `[valid_len .. seq_len)` + Q2_g32 / K_mean4 into persistent FP8 bank.
void launch_attn_sync_fp8_kv(const void* k_cache_bf16, const void* v_cache_bf16,
                             const AttnFp8BankLayerView& fp8_view, std::uint32_t valid_len,
                             std::uint32_t seq_len, std::uint32_t nkv, void* stream);

/// SM121 FP8 Tensor-Core FlashAttention-2 (`16Q/2KV/HD=256`, 16-tok tiled + fused
/// `O * sigmoid(gate) -> NVFP4 + 128x4 swz` epilogue + incremental persistent FP8 KV shadow
/// + Stratified Multipole Q2 FlashAttention-2 SMQ2-8 exact peaks + stratified MC background).
void launch_attn_prefill_fp8_tc(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16, const void* gate_bf16,
    void* o_bf16_opt, std::uint8_t* o_fp4_opt, std::uint8_t* o_sf_swz_opt, float inv_g_a,
    const AttnFp8BankLayerView& fp8_view, std::uint32_t fp8_valid_len,
    std::uint16_t* blk_lists_scratch, std::uint16_t* blk_counts_scratch,
    float* blk_mc_weight_scratch, std::uint32_t blk_list_stride, void* o_raw_tmp_bf16,
    std::uint32_t num_tokens, std::uint32_t start_pos, std::uint32_t nq, std::uint32_t nkv,
    std::uint32_t head_dim, bool force_dense, void* stream,
    std::uint32_t gate_tok_stride = 0u, std::uint32_t gate_head_stride = 0u,
    const std::uint8_t* q_fp8_opt = nullptr, const float* q_sc_opt = nullptr, bool out_is_mx8 = false,
    std::uint32_t quest_valid_len = 0u);

/// Exact BF16 FlashAttention-2 prefill (`16Q/2KV/HD=256`) for parity verification / short sequences.
void launch_attn_prefill_bf16_tc(const void* q_bf16, const void* k_cache_bf16,
                                 const void* v_cache_bf16, const void* gate_bf16, void* o_bf16_opt,
                                 std::uint8_t* o_fp4_opt, std::uint8_t* o_sf_swz_opt, float inv_g_a,
                                 void* o_raw_tmp_bf16, std::uint32_t num_tokens,
                                 std::uint32_t start_pos, std::uint32_t nq, std::uint32_t nkv,
                                 std::uint32_t head_dim, void* stream);

/// SM121 FP8 Tensor-Core GQA=8 Split-K decode/verify (`K=1..16`, CUDA-graph safe!):
///   - `seq_len <= budget` or `force_dense`: exact full-context FP8 KV
///   - `seq_len > budget` & `!force_dense`: Hierarchical Multipole Attention HMA-16
///     (exact per-token FP8 on top-K 16-tok peak/sink/local blocks + far-field K_mean16/V_mean16!)
void launch_attn_decode_gqa8_fp8_splitk(
    const void* q_bf16, const AttnFp8BankLayerView& fp8_view, const void* gate_bf16, void* o_bf16,
    float* split_o_f32, float* split_ml_f32, std::uint16_t* blk_scores_h16, int* head_max_i32,
    std::uint16_t* blk_lists_scratch, std::uint16_t* blk_counts_scratch,
    float* blk_mc_weight_scratch, std::uint32_t blk_list_stride, std::uint32_t num_rows,
    const std::uint32_t* d_step_pos, std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
    std::uint32_t max_splits, bool force_dense, void* stream);

/// 2-warp `m16n8k16` TC GQA=8 Split-K decode/verify (`K=1..16`, `cp.async.ca`) + fused `O*sigmoid(gate)`!
/// CUDA-graph safe via device-resident `d_step_pos[0..1]` (`pos0`, `total_kv_len`).
void launch_attn_decode_gqa8_splitk(const void* q_bf16, const void* k_cache_bf16,
                                    const void* v_cache_bf16, const void* gate_bf16, void* o_bf16,
                                    float* split_o_f32, float* split_ml_f32,
                                    std::uint32_t num_rows, const std::uint32_t* d_step_pos,
                                    std::uint32_t nq, std::uint32_t nkv, std::uint32_t head_dim,
                                    std::uint32_t max_splits, void* stream);

// ── MoE (`kernels_moe.cu`) ───────────────────────────────────────────────────

void launch_moe_router_softmax_topk(const float* logits_f32, std::uint32_t* topk_ids,
                                    float* topk_weights, std::uint32_t num_tokens,
                                    std::uint32_t num_experts, std::uint32_t top_k, void* stream);

void launch_moe_router_k1_fused(const void* normed_bf16, const void* router_w_bf16,
                                float* logits_scratch, std::uint32_t* done_cnt,
                                std::uint32_t* topk_ids, float* topk_weights, void* stream);

void launch_moe_router_fused_prefill(const void* normed_bf16, const void* router_w_bf16,
                                     std::uint32_t* topk_ids, float* topk_weights,
                                     std::uint32_t num_tokens, void* stream);

void launch_moe_router_fused_fp8_prefill(const std::uint8_t* normed_fp8, const float* normed_sc,
                                         const std::uint8_t* router_w_fp8,
                                         const float* router_w_sc, std::uint32_t* topk_ids,
                                         float* topk_weights, std::uint32_t num_tokens,
                                         void* stream);

void launch_moe_router_fused_nvfp4_prefill(const std::uint8_t* a_fp4, const std::uint8_t* a_sc_lin,
                                           const std::uint8_t* router_w_q,
                                           const std::uint8_t* router_w_s,
                                           const float* router_w_s2, float a_g_scale,
                                           std::uint32_t* topk_ids, float* topk_weights,
                                           std::uint32_t num_tokens, void* stream);

/// Wave D3: Single-launch 100% exact BF16 TC Split-K=4 MoE Router (`K=1..16`, E=256, H=2048, top-8).
void launch_moe_router_bf16_fused(const void* normed_bf16, const void* router_w_bf16,
                                  float* logits_scratch, std::uint32_t* done_cnt,
                                  std::uint32_t* topk_ids, float* topk_weights,
                                  std::uint32_t num_rows, void* stream,
                                  std::uint32_t* tc3_ws_opt = nullptr,
                                  bool tc3_has_shared = false);

/// Wave D1: Single-launch fused FP8 MoE Router (`K=1..16`, 256 experts, H=2048, top-8).
void launch_moe_router_fp8_fused(const void* normed_bf16, const std::uint8_t* router_w_fp8,
                                 const float* router_w_sc, float* logits_scratch,
                                 std::uint32_t* done_cnt, std::uint32_t* topk_ids,
                                 float* topk_weights, std::uint32_t num_rows, void* stream);

bool moe_prefill_uses_int6_g16(std::uint32_t num_tokens, std::uint32_t hidden,
                               std::uint32_t inter);

void launch_moe_shared_prefill_w4a4_bf16(const std::uint8_t* a_fp4, const std::uint8_t* a_sc_lin,
                                         float a_g_scale, float act_inv_g,
                                         const Nvfp4LinearView& sh_gate,
                                         const Nvfp4LinearView& sh_up,
                                         const Nvfp4LinearView& sh_down,
                                         const float* precomp_sh_scale_opt,
                                         std::uint8_t* act_q_scratch,
                                         std::uint8_t* act_sc_scratch, void* sh_out_bf16_buf,
                                         std::uint32_t num_tokens, void* stream,
                                         bool sh_int8 = false);

void launch_moe_prefill_w4a4(const void* normed_bf16, const std::uint32_t* topk_ids,
                             const float* topk_weights, const void* shared_out_bf16,
                             const void* shared_gate_w_bf16, const MoeRoutedLayerPtrs& routed,
                             void* output_bf16, std::uint8_t* a_q_buf, std::uint8_t* a_sc_buf,
                             std::uint8_t* act_q_buf, std::uint8_t* act_sc_buf,
                             void* expert_down_bf16, int* expert_offsets, int* sorted_token_ids,
                             int* token_to_perm, std::uint32_t num_tokens,
                             std::uint32_t num_experts, std::uint32_t top_k, std::uint32_t hidden,
                             std::uint32_t inter, void* stream,
                             bool a_already_quantized = false,
                             std::uint32_t* tile_desc_buf = nullptr,
                             std::uint32_t* tile_cnt_buf = nullptr,
                             void* hidden_inout_bf16 = nullptr,
                             void* dspark_taps_bf16 = nullptr, std::uint32_t tap_slot = 0u,
                             std::uint32_t num_taps = 5u, const void* next_norm_w = nullptr,
                             void* next_normed_bf16_opt = nullptr,
                             std::uint8_t* next_fp4_q_opt = nullptr,
                             std::uint8_t* next_sf_swz_opt = nullptr, float rms_eps = 1e-6f,
                             float next_inv_g_a = 16.0f,
                             const float* precomp_sh_scale_opt = nullptr,
                             bool shared_out_prescaled = false,
                             bool shared_out_is_int8 = false,
                             void* wait_event_before_unperm = nullptr, bool next_is_mx8 = false);

/// Persistent double-buffered TC3 MoE decode/verify (`K=1..64`, `.ca.L2::256B`, shared expert fused)
/// + fused top-8 slot blend + `sigmoid(shared_gate)*shared` + residual add + optional DSpark tap
/// capture + optional next layer's offset-1 RMSNorm!
void launch_moe_decode_tc3_fused(
    const void* normed_bf16, const std::uint32_t* topk_ids, const float* topk_weights,
    const MoeRoutedLayerPtrs& routed, const Nvfp4LinearView& sh_gate, const Nvfp4LinearView& sh_up,
    const Nvfp4LinearView& sh_down, const void* shared_gate_w_bf16, std::uint32_t* tc3_ws,
    void* tc3_act_bf16, void* tc3_slots_bf16, void* shared_out_bf16, void* hidden_inout_bf16,
    void* dspark_tap_out_opt, const void* next_norm_w_opt, void* next_normed_out_opt,
    std::uint32_t num_rows, std::uint32_t top_k, std::uint32_t hidden, float rms_eps,
    void* stream, std::uint32_t dspark_tap_row_stride = 0u, bool plan_already_built = false);

// ── DSpark-15 Drafter (`kernels_dspark.cu`) ──────────────────────────────────

void launch_bf16_residual_add_inplace(void* dst_bf16, const void* src_bf16,
                                      std::uint32_t total_elems, void* stream);

void launch_bf16_residual_add_rms_norm_plain(void* hidden_bf16, const void* src_bf16,
                                             const void* norm_w_bf16, void* normed_out_bf16,
                                             std::uint32_t rows, std::uint32_t dim, float eps,
                                             void* stream);

void launch_dspark_quantize_nvfp4(const void* w_bf16, std::uint8_t* w_q, std::uint8_t* w_s,
                                  float* d_s2_out, std::uint32_t N, std::uint32_t K, void* stream);

void launch_dspark_gather_hot_lm_head_nvfp4(const void* target_lm_head_w,
                                            const float* target_row_scales, bool target_is_fp8,
                                            const std::uint32_t* d_hot_ids, std::uint32_t hot_n,
                                            std::uint32_t hidden_size, std::uint8_t* out_q,
                                            std::uint8_t* out_s, float* d_s2_out, void* stream);

void launch_dspark_compute_w2_norms(const void* markov_w2_bf16, float* w2_norms_f32,
                                    std::uint32_t vocab_size, std::uint32_t markov_rank,
                                    void* stream);

void launch_dspark_gather_hot_lm_head_fp8(const void* target_lm_head_w,
                                          const float* target_row_scales, bool target_is_fp8,
                                          const std::uint32_t* d_hot_ids, std::uint32_t hot_n,
                                          std::uint32_t hidden_size, std::uint8_t* out_fp8,
                                          float* out_scales, void* stream);

void launch_dspark_gather_hot_markov_w2_fp8(const void* markov_w2_bf16,
                                            const std::uint32_t* d_hot_ids, std::uint32_t hot_n,
                                            std::uint32_t markov_rank, std::uint8_t* out_fp8,
                                            float* out_scales, float* out_norms_f32, void* stream);

void launch_dspark_tap_pack(const void* src_bf16, void* dst_taps_bf16, std::uint32_t rows,
                            std::uint32_t hidden_size, std::uint32_t tap_slot,
                            std::uint32_t num_taps, void* stream);

struct DsparkCtxLayerPtrs {
  const void* k_norm[5]{};
  void* k_ring[5]{};
  void* v_ring[5]{};
};

void launch_dspark_ctx_kv_scatter(const void* ctx_kv_bf16, const DsparkCtxLayerPtrs& ptrs,
                                  std::uint32_t rows, std::uint32_t pos0, std::uint32_t ring_cap,
                                  std::uint32_t nkv, std::uint32_t hd, float theta, float eps,
                                  void* stream, const std::uint32_t* d_pos0_opt = nullptr);

void launch_dspark_qkv_norm_rope(const void* qkv_bf16, const void* q_norm_w, const void* k_norm_w,
                                 const std::uint32_t* d_pos, void* q_out, void* k_out, void* v_out,
                                 std::uint32_t rows, std::uint32_t nq, std::uint32_t nkv,
                                 std::uint32_t hd, float theta, float eps, void* stream);

void launch_dspark_bidir_attn_d256(const void* q_bf16, const void* k_ctx_bf16,
                                   const void* v_ctx_bf16, const void* k_blk_bf16,
                                   const void* v_blk_bf16, float* partials_f32, void* out_bf16,
                                   const std::uint32_t* d_ctx_info, std::uint32_t blk_len,
                                   std::uint32_t nq, std::uint32_t nkv, std::uint32_t hd,
                                   std::uint32_t ring_cap, void* stream);

void launch_dspark_markov_conf_step(const void* base_logits_bf16, const void* h_norm_bf16,
                                    const void* markov_w1_bf16, const void* markov_w2_bf16,
                                    const std::uint8_t* markov_w2_hot_fp8,
                                    const float* markov_w2_hot_scales,
                                    const float* markov_w2_norms_f32,
                                    const std::uint32_t* d_hot_ids, const void* conf_w_bf16,
                                    const void* conf_b_bf16, const std::uint32_t* d_anchor_tok,
                                    std::uint32_t* d_draft_toks, float* d_draft_conf,
                                    void* scratch_buf, std::uint32_t block_size,
                                    std::uint32_t logit_cols, std::uint32_t hidden_size,
                                    std::uint32_t markov_rank, void* stream);

// ── Omnimodal Submodules (`kernels_omni.cu`) ─────────────────────────────────

void launch_layer_norm_bf16(const void* x_bf16, const void* w_bf16, const void* b_bf16,
                            void* out_bf16, std::uint32_t rows, std::uint32_t dim, float eps,
                            void* stream);

void launch_bias_add_inplace_bf16(void* x_bf16, const void* bias_bf16, std::uint32_t rows,
                                  std::uint32_t dim, void* stream);

void launch_bias_gelu_bf16(void* x_bf16, const void* bias_bf16, std::uint32_t rows,
                           std::uint32_t dim, bool tanh_approx, void* stream);

void launch_bias_relu_bf16(void* x_bf16, const void* bias_bf16, std::uint32_t rows,
                           std::uint32_t dim, void* stream);

void launch_bias_add_residual_bf16(const void* x_bf16, const void* bias_bf16, void* resid_bf16,
                                   std::uint32_t rows, std::uint32_t dim, void* stream);

void launch_whisper_conv1d_gelu(const void* in_bf16, const void* w_bf16, const void* b_bf16,
                                void* out_bf16, std::uint32_t c_in, std::uint32_t c_out,
                                std::uint32_t t_in, std::uint32_t stride, void* stream);

void launch_whisper_transpose_pos_add_bf16(const void* conv2_bf16, const void* embed_pos_bf16,
                                           void* out_bf16, std::uint32_t t_enc,
                                           std::uint32_t d_model, std::uint32_t past_frames,
                                           std::uint32_t max_pos, void* stream);

void launch_siglip_nearest_pos_embed_add_bf16(void* h_bf16, const void* pos_emb_bf16,
                                              std::uint32_t ph, std::uint32_t pw,
                                              std::uint32_t hidden, std::uint32_t side,
                                              void* stream);

void launch_vit_window_2x2_reorder_bf16(const void* in_bf16, void* out_bf16, std::uint32_t ph,
                                        std::uint32_t pw, std::uint32_t dim, void* stream);

void launch_vit_window4_mha_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                                 void* out_bf16, std::uint32_t num_windows, std::uint32_t n_heads,
                                 std::uint32_t hd, void* stream);

void launch_vit_window4_mean_add_bf16(const void* x_bf16, const void* bias_bf16,
                                      const void* win_resid_bf16, void* out_bf16,
                                      std::uint32_t num_windows, std::uint32_t dim, void* stream);

void launch_full_mha_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                          void* out_bf16, std::uint32_t q_len, std::uint32_t kv_len,
                          std::uint32_t n_heads, std::uint32_t hd, bool causal, void* stream,
                          std::uint32_t chunk_size = 0u);

void launch_avg_pool1d_bf16(const void* in_bf16, void* out_bf16, std::uint32_t t_in,
                            std::uint32_t dim, std::uint32_t step, void* stream);

void launch_spatial_merge_2x2_bf16(const void* in_bf16, void* out_bf16, std::uint32_t h,
                                   std::uint32_t w, std::uint32_t dim, void* stream);

void launch_rms_norm_plain_bf16(const void* x_bf16, const void* w_bf16, void* out_bf16,
                                std::uint32_t rows, std::uint32_t dim, float eps, void* stream);

void launch_l2_norm_rows_bf16(void* x_bf16, std::uint32_t rows, std::uint32_t dim, void* stream);

void launch_llama_rope_bf16(void* q_bf16, void* k_bf16, std::uint32_t start_pos,
                            std::uint32_t rows, std::uint32_t nq, std::uint32_t nkv,
                            std::uint32_t hd, float theta, void* stream);

void launch_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                        std::uint32_t total_elems, void* stream);

// CUDA-graph-safe TTS K=1 decode primitives
void launch_tts_decode_rope_cache_bf16(void* q_bf16, const void* k_in_bf16, const void* v_in_bf16,
                                       void* k_cache_bf16, void* v_cache_bf16,
                                       const std::uint32_t* d_pos, std::uint32_t n_heads,
                                       std::uint32_t hd, float theta, void* stream);

void launch_tts_decode_mha_bf16(const void* q_bf16, const void* k_cache_bf16,
                                const void* v_cache_bf16, void* out_bf16,
                                const std::uint32_t* d_pos, std::uint32_t n_heads,
                                std::uint32_t hd, void* stream);

void launch_argmax_bf16_u32(const void* logits_bf16, std::uint32_t* d_out_tok,
                            std::uint32_t vocab_size, void* stream);

}  // namespace glitter::minicpmo
