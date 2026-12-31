// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "kernels_minicpmo.hpp"

namespace glitter::minicpmo {

/// Native Glitter DSpark-15 speculative drafter for MiniCPM-o 5.5
/// (`openbmb/MiniCPM-o-5_5-VL-only-DSpark`).
///
/// Architecture:
///   - 5 standard Qwen3 bidirectional layers (`H=2048, I=6144, 8Q/2KV/HD=256, rope_dim=256,
///     theta=1e7`, plain Qwen3 RMSNorm) quantized at load time to SM121 NVFP4 (~145 MB).
///   - Conditions on 5 target Full-Attention layer outputs `[3, 11, 19, 27, 35]`:
///     `fc [2048, 10240]` -> `hidden_norm` -> fused 5-layer `ctx_kv` -> 2048-slot ring KV/bank.
///   - Shares target `embed_tokens` + Wave 5E-8 Q2-exact 248K `lm_head`.
///   - Cauchy-Schwarz exact screened Markov rank-256 (`markov_w1/w2 [248168, 256]`) + learned
///     `confidence_head [1, 2304]` running 100% on-GPU inside a single per-bank CUDA graph!
class MiniCpmoDsparkDrafter {
 public:
  static constexpr std::uint32_t kNumLayers = 5u;
  static constexpr std::uint32_t kNumTaps = 5u;
  static constexpr std::uint32_t kTapLayers[kNumTaps] = {3u, 11u, 19u, 27u, 35u};
  static constexpr std::uint32_t kHidden = 2048u;
  static constexpr std::uint32_t kInter = 6144u;
  static constexpr std::uint32_t kNumQHeads = 8u;
  static constexpr std::uint32_t kNumKvHeads = 2u;
  static constexpr std::uint32_t kHeadDim = 256u;
  static constexpr std::uint32_t kQDim = kNumQHeads * kHeadDim;    // 2048
  static constexpr std::uint32_t kKvDim = kNumKvHeads * kHeadDim;  // 512
  static constexpr std::uint32_t kBlockSize = 15u;
  static constexpr std::uint32_t kVerifyBlockSize = kBlockSize + 1u;  // 16: anchor + 15 drafts
  static constexpr std::uint32_t kMaskTokenId = 248142u;
  static constexpr std::uint32_t kVocabSize = 248168u;
  static constexpr std::uint32_t kMarkovRank = 256u;
  static constexpr std::uint32_t kRingCap = 2048u;
  static constexpr float kRopeTheta = 10000000.0f;
  static constexpr float kRmsEps = 1e-6f;
  static constexpr int kMaxBanks = 16;

  static constexpr int tap_slot_for_layer(std::uint32_t layer_idx) noexcept {
    for (std::uint32_t i = 0u; i < kNumTaps; ++i) {
      if (kTapLayers[i] == layer_idx) return static_cast<int>(i);
    }
    return -1;
  }

  struct Q2LmHeadView {
    const std::uint32_t* codes{nullptr};
    const void* scales_h2{nullptr};
    int* row_max{nullptr};
    std::uint32_t* cand_count{nullptr};
    std::uint32_t* cand_ids{nullptr};
  };

  MiniCpmoDsparkDrafter() = default;
  ~MiniCpmoDsparkDrafter();
  MiniCpmoDsparkDrafter(const MiniCpmoDsparkDrafter&) = delete;
  MiniCpmoDsparkDrafter& operator=(const MiniCpmoDsparkDrafter&) = delete;

  [[nodiscard]] bool load(const std::string& safetensors_path, int num_banks,
                          std::uint32_t valid_vocab_size, void* stream,
                          std::string* err_out = nullptr);
  /// Build L2-friendly Hot-49K FP8 draft LM head (~96 MiB) + Hot-49K FP8 `markov_w2` (~12 MiB)
  /// from the target LM head and DSpark's `markov_w2` for 4-5x faster propose (~1.5 ms total).
  [[nodiscard]] bool build_hot_vocab(const void* d_target_lm_head_w,
                                     const float* d_target_lm_head_row_scale,
                                     bool target_lm_head_is_fp8, std::uint32_t vocab_size,
                                     std::uint32_t hidden_size, void* stream,
                                     std::string* err_out = nullptr);
  void release();

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] std::size_t total_bytes() const noexcept { return total_bytes_; }

  void reset_bank(int bank) noexcept;
  void rewind_bank(int bank, std::uint32_t new_ctx_len) noexcept;
  [[nodiscard]] std::uint32_t bank_ctx_len(int bank) const noexcept {
    return (bank >= 0 && bank < num_banks_) ? bank_ctx_end_[bank] : 0u;
  }

  /// Project & ingest `n_rows` newly committed target hidden taps (`[n_rows, 5 * 2048]` BF16)
  /// starting at KV position `pos0` into `bank`'s 2048-slot ring KV cache.
  [[nodiscard]] bool append_context(int bank, const void* d_taps_5h, std::uint32_t n_rows,
                                    std::uint32_t pos0, void* stream,
                                    std::string* err_out = nullptr);

  /// Run the 5-layer bidirectional DSpark-15 drafter + shared LM head +
  /// Cauchy-Schwarz exact Markov rank-256 + confidence head (CUDA-graphed per bank!).
  /// Produces `out_block[0..15]` (`out_block[0] == anchor_token`, `out_block[1..15]` = 15 drafts)
  /// and `out_conf[0..15]`.
  [[nodiscard]] bool propose(int bank, std::uint32_t anchor_token, std::uint32_t position,
                             const void* d_target_embed, const void* d_lm_head_w,
                             const float* d_lm_head_row_scale, bool lm_head_is_fp8,
                             const Q2LmHeadView* q2_lm_head, void* d_shared_logits,
                             std::uint32_t out_block[kVerifyBlockSize],
                             float out_conf[kVerifyBlockSize], void* stream,
                             std::string* err_out = nullptr);

  /// Choose optimal verify width `K in [2, max_k]` from per-draft confidence scores.
  [[nodiscard]] static std::uint32_t choose_verify_k(const float conf[kVerifyBlockSize],
                                                     std::uint32_t max_k,
                                                     float cum_threshold = 0.20f,
                                                     std::uint32_t ctx_len = 0u) noexcept;

 private:
  struct LayerWeights {
    void* input_norm{nullptr};
    void* post_attn_norm{nullptr};
    void* q_norm{nullptr};
    void* k_norm{nullptr};
    Nvfp4LinearView qkv{};   // [3072, 2048]
    Nvfp4LinearView o{};     // [2048, 2048]
    Nvfp4LinearView gate{};  // [6144, 2048]
    Nvfp4LinearView up{};    // [6144, 2048]
    Nvfp4LinearView down{};  // [2048, 6144]
  };

  bool loaded_{false};
  bool use_nvfp4_{true};
  int num_banks_{1};
  std::uint32_t vocab_size_{kVocabSize};
  std::size_t total_bytes_{0};
  std::uint32_t bank_ctx_start_[kMaxBanks]{};
  std::uint32_t bank_ctx_end_[kMaxBanks]{};

#if GLITTER_HAS_CUDA
  void* d_weight_slab_{nullptr};
  void* d_hot_slab_{nullptr};
  void* d_kv_slab_{nullptr};
  void* d_scratch_slab_{nullptr};
  void* h_pinned_{nullptr};

  bool has_hot_vocab_{false};
  std::uint32_t hot_vocab_size_{0u};
  std::uint32_t* d_hot_ids_{nullptr};
  std::uint8_t* d_hot_lm_fp8_{nullptr};
  float* d_hot_lm_scales_{nullptr};
  std::uint8_t* d_hot_w2_fp8_{nullptr};
  float* d_hot_w2_scales_{nullptr};
  float* d_hot_w2_norms_{nullptr};

  Nvfp4LinearView fc_{};           // [2048, 10240]
  Nvfp4LinearView fused_ctx_kv_{}; // [5 * 1024, 2048]
  void* d_hidden_norm_{nullptr};
  void* d_final_norm_{nullptr};
  void* d_markov_w1_{nullptr};     // [V, 256] BF16
  void* d_markov_w2_{nullptr};     // [V, 256] BF16
  float* d_markov_w2_norms_{nullptr}; // [V] F32
  void* d_conf_w_{nullptr};        // [1, 2304] BF16
  void* d_conf_b_{nullptr};        // [1] BF16
  LayerWeights layers_[kNumLayers]{};

  void* d_k_ring_[kMaxBanks][kNumLayers]{};
  void* d_v_ring_[kMaxBanks][kNumLayers]{};

  // Scratch sub-pointers
  void* d_ctx_hidden_{nullptr};
  void* d_ctx_kv_{nullptr};
  void* d_stream_{nullptr};
  void* d_norm_{nullptr};
  void* d_qkv_{nullptr};
  void* d_q_{nullptr};
  void* d_k_{nullptr};
  void* d_v_{nullptr};
  float* d_attn_partials_{nullptr};
  void* d_attn_out_{nullptr};
  void* d_acc_{nullptr};
  void* d_mlp_gate_{nullptr};
  void* d_mlp_up_{nullptr};
  void* d_mlp_act_{nullptr};
  void* d_markov_scratch_{nullptr};
  std::uint8_t* d_quant_fp4_{nullptr};
  std::uint8_t* d_quant_sf_{nullptr};
  std::uint32_t* d_step_hdr_{nullptr};
  std::uint32_t* d_block_toks_{nullptr};
  std::uint32_t* d_block_pos_{nullptr};
  std::uint32_t* d_ctx_ring_info_{nullptr};
  std::uint32_t* d_anchor_{nullptr};
  std::uint32_t* d_draft_toks_{nullptr};
  float* d_draft_conf_{nullptr};

  void* graph_exec_[kMaxBanks]{};
  void* graph_logits_ptr_[kMaxBanks]{};
  bool graph_failed_[kMaxBanks]{};
  std::uint32_t warmup_runs_[kMaxBanks]{};
#endif
};

}  // namespace glitter::minicpmo
