// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "minicpmo_tokenizer.hpp"

namespace glitter::minicpmo {

// ── 0. Zero-Dep Base64, Image (PNG/JPEG/WebP/PPM), & Audio (WAV->16kHz) ─────

[[nodiscard]] bool decode_base64(std::string_view in, std::vector<std::uint8_t>& out);

[[nodiscard]] bool decode_image_bytes(const std::uint8_t* data, std::size_t len,
                                      std::uint32_t& out_w, std::uint32_t& out_h,
                                      std::vector<std::uint8_t>& rgb_out,
                                      std::string* err_out = nullptr);

[[nodiscard]] bool decode_image_uri_or_path(std::string_view src, std::uint32_t& out_w,
                                            std::uint32_t& out_h,
                                            std::vector<std::uint8_t>& rgb_out,
                                            std::string* err_out = nullptr);

[[nodiscard]] bool decode_wav_pcm_16k(const std::uint8_t* data, std::size_t len,
                                      std::vector<float>& pcm_16k_out,
                                      std::string* err_out = nullptr);

[[nodiscard]] bool decode_audio_uri_or_path(std::string_view src, std::vector<float>& pcm_16k_out,
                                            std::string* err_out = nullptr);

// ── 1. Exact Canvas M-RoPE 3D Position Builder + MiniCPM-V HD Slicing ───────

struct CanvasImageSpec {
  std::uint32_t thumb_tokens{0};
  std::uint32_t thumb_h{0};
  std::uint32_t thumb_w{0};
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  std::uint32_t slice_tokens{0};
  std::uint32_t slice_h{0};
  std::uint32_t slice_w{0};
  std::uint32_t row_sep_len{1};

  [[nodiscard]] std::uint32_t num_slices() const noexcept { return rows * cols; }
  [[nodiscard]] std::uint32_t num_tokens() const noexcept {
    std::uint32_t n = 1u + thumb_tokens + 1u;
    if (num_slices() > 0u) {
      n += num_slices() * (1u + slice_tokens + 1u);
      if (rows > 1u) n += (rows - 1u) * row_sep_len;
    }
    return n;
  }
};

struct CanvasPos3D {
  std::vector<std::uint32_t> pos_t;
  std::vector<std::uint32_t> pos_h;
  std::vector<std::uint32_t> pos_w;
};

struct SlicedImageRgb {
  std::vector<std::uint8_t> thumb_rgb;
  std::uint32_t thumb_w{0};
  std::uint32_t thumb_h{0};
  std::uint32_t grid_rows{0};
  std::uint32_t grid_cols{0};
  std::uint32_t slice_w{0};
  std::uint32_t slice_h{0};
  std::vector<std::vector<std::uint8_t>> slices_rgb;  // row-major [grid_rows * grid_cols]
};

[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> compute_llm_grid(
    std::uint32_t n_tokens, std::uint32_t vit_h, std::uint32_t vit_w) noexcept;

/// Exact MiniCPM-V HD slicing grid selection (`(cols, rows)`, or `(0, 0)` when no slices needed).
[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> minicpmv_best_grid(
    std::uint32_t width, std::uint32_t height, std::uint32_t max_slice_nums = 9u,
    std::uint32_t scale_resolution = 448u) noexcept;

/// Slice RGB8 image into MiniCPM-V thumbnail + optional HD grid slices aligned to `size_divisor=56`.
[[nodiscard]] SlicedImageRgb minicpmv_slice_image_rgb(const std::uint8_t* rgb, std::uint32_t width,
                                                      std::uint32_t height,
                                                      std::uint32_t max_slice_nums = 9u,
                                                      std::uint32_t scale_resolution = 448u,
                                                      std::uint32_t size_divisor = 56u);

/// Forward-only canvas M-RoPE emitter for both single-turn and incremental full-duplex feeds.
class CanvasStreamPositions {
 public:
  void reset() noexcept {
    pos_ = 0u;
    text_pos_ = 0u;
  }
  [[nodiscard]] std::uint32_t cursor_pos() const noexcept { return pos_; }
  [[nodiscard]] std::uint32_t text_pos() const noexcept { return text_pos_; }

  void emit_text(std::uint32_t length, CanvasPos3D& out);
  void emit_image(const CanvasImageSpec& spec, CanvasPos3D& out);

 private:
  std::uint32_t pos_{0u};
  std::uint32_t text_pos_{0u};
};

// ── 2. Whisper-Medium 24L Streaming Audio Encoder (`apm` + `audio_proj`) ────

class WhisperAudioEncoder {
 public:
  static constexpr std::uint32_t kNumLayers = 24u;
  static constexpr std::uint32_t kDModel = 1024u;
  static constexpr std::uint32_t kNumHeads = 16u;
  static constexpr std::uint32_t kHeadDim = 64u;
  static constexpr std::uint32_t kFfnDim = 4096u;
  static constexpr std::uint32_t kNumMels = 80u;
  static constexpr std::uint32_t kMaxFrames = 1500u;
  static constexpr std::uint32_t kPoolStep = 5u;
  static constexpr std::uint32_t kOfflineChunkFrames = 50u;  // 1.0 s causal chunk mask
  static constexpr std::uint32_t kOutDim = 2048u;

  WhisperAudioEncoder() = default;
  ~WhisperAudioEncoder();

  [[nodiscard]] bool load(const GlitFile& gf, const std::byte* payload_slab,
                          std::string* err_out = nullptr);
  void release();
  void reset_stream_cache() noexcept { cached_frames_ = 0u; }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] std::uint32_t cached_frames() const noexcept { return cached_frames_; }

  /// Extract Whisper 80-bin log-Mel spectrogram (`[80, T_mel]`) from 16 kHz mono float PCM
  /// using exact mixed-radix `16 x 25 = 400`-point Cooley-Tukey FFT.
  static void compute_log_mel_16k(const float* pcm_16k, std::size_t num_samples,
                                  std::vector<float>& mel_out, std::uint32_t& t_mel_out);

  /// Encode 16 kHz mono float PCM -> `[n_tokens, 2048]` BF16 on GPU (`d_out_bf16`).
  /// When `streaming == true`, appends to the 1500-frame Whisper KV cache (bidirectional over cache).
  /// When `streaming == false`, applies MiniCPM-o's exact 1.0 s `subsequent_chunk_mask(chunk=50)`.
  [[nodiscard]] bool encode_pcm_16k(const float* pcm_16k, std::size_t num_samples, bool streaming,
                                    const void*& d_out_bf16, std::uint32_t& out_tokens,
                                    void* stream, std::string* err_out = nullptr);

 private:
  struct LayerPtrs {
    const void* ln1_w{nullptr};
    const void* ln1_b{nullptr};
    const void* q_w{nullptr};
    const void* q_b{nullptr};
    const void* k_w{nullptr};
    const void* v_w{nullptr};
    const void* v_b{nullptr};
    const void* o_w{nullptr};
    const void* o_b{nullptr};
    const void* ln2_w{nullptr};
    const void* ln2_b{nullptr};
    const void* fc1_w{nullptr};
    const void* fc1_b{nullptr};
    const void* fc2_w{nullptr};
    const void* fc2_b{nullptr};
  };

  bool loaded_{false};
  std::uint32_t cached_frames_{0u};
  const void* conv1_w_{nullptr};
  const void* conv1_b_{nullptr};
  const void* conv2_w_{nullptr};
  const void* conv2_b_{nullptr};
  const void* embed_pos_{nullptr};
  const void* final_ln_w_{nullptr};
  const void* final_ln_b_{nullptr};
  const void* proj1_w_{nullptr};
  const void* proj1_b_{nullptr};
  const void* proj2_w_{nullptr};
  const void* proj2_b_{nullptr};
  LayerPtrs layers_[kNumLayers]{};

#if GLITTER_HAS_CUDA
  void* d_kv_slab_{nullptr};
  void* d_k_cache_[kNumLayers]{};
  void* d_v_cache_[kNumLayers]{};
  void* d_work_slab_{nullptr};
  void* d_mel_bf16_{nullptr};
  void* d_conv1_out_{nullptr};
  void* d_conv2_out_{nullptr};
  void* d_hidden_{nullptr};
  void* d_norm_{nullptr};
  void* d_q_{nullptr};
  void* d_attn_out_{nullptr};
  void* d_ffn_{nullptr};
  void* d_proj_{nullptr};
  void* d_pooled_{nullptr};
#endif
};

// ── 3. MiniCPMV4_7 27L SigLIP + Layer-6 Window `vit_merger` + Resampler ─────

class MiniCpmVisionEncoder {
 public:
  static constexpr std::uint32_t kNumLayers = 27u;
  static constexpr std::uint32_t kInsertLayer = 6u;  // Applied AFTER layer index 6!
  static constexpr std::uint32_t kHidden = 1152u;
  static constexpr std::uint32_t kNumHeads = 16u;
  static constexpr std::uint32_t kHeadDim = 72u;
  static constexpr std::uint32_t kMlpDim = 4304u;
  static constexpr std::uint32_t kPatchSize = 14u;
  static constexpr std::uint32_t kPosSide = 70u;  // 980 / 14 = 70
  static constexpr std::uint32_t kMergerInter = 17216u;
  static constexpr std::uint32_t kOutDim = 2048u;

  MiniCpmVisionEncoder() = default;
  ~MiniCpmVisionEncoder();

  [[nodiscard]] bool load(const GlitFile& gf, const std::byte* payload_slab,
                          std::string* err_out = nullptr);
  void release();
  [[nodiscard]] bool loaded() const noexcept { return loaded_; }

  /// Encode single RGB8 crop `[height, width, 3]` (resized to multiples of `4*14 = 56`)
  /// -> `[n_vis_tokens, 2048]` BF16 on GPU, plus `(grid_h, grid_w)` for Canvas M-RoPE.
  [[nodiscard]] bool encode_rgb(const std::uint8_t* rgb, std::uint32_t width, std::uint32_t height,
                                const void*& d_out_bf16, std::uint32_t& out_tokens,
                                std::uint32_t& out_grid_h, std::uint32_t& out_grid_w, void* stream,
                                std::string* err_out = nullptr);

  /// Encode RGB8 image with full MiniCPM-V HD slicing (thumbnail + up to `max_slice_nums` slices)
  /// into ONE contiguous GPU `[total_vis_tokens, 2048]` BF16 buffer + exact `CanvasImageSpec`.
  [[nodiscard]] bool encode_rgb_hd(const std::uint8_t* rgb, std::uint32_t width,
                                   std::uint32_t height, std::uint32_t max_slice_nums,
                                   const void*& d_out_bf16, std::uint32_t& total_tokens,
                                   CanvasImageSpec& spec_out, void* stream,
                                   std::string* err_out = nullptr);

 private:
  struct LayerPtrs {
    const void* ln1_w{nullptr};
    const void* ln1_b{nullptr};
    const void* q_w{nullptr};
    const void* q_b{nullptr};
    const void* k_w{nullptr};
    const void* k_b{nullptr};
    const void* v_w{nullptr};
    const void* v_b{nullptr};
    const void* o_w{nullptr};
    const void* o_b{nullptr};
    const void* ln2_w{nullptr};
    const void* ln2_b{nullptr};
    const void* fc1_w{nullptr};
    const void* fc1_b{nullptr};
    const void* fc2_w{nullptr};
    const void* fc2_b{nullptr};
  };

  bool loaded_{false};
  const void* patch_w_{nullptr};
  const void* patch_b_{nullptr};
  const void* pos_emb_{nullptr};
  const void* post_ln_w_{nullptr};
  const void* post_ln_b_{nullptr};
  LayerPtrs layers_[kNumLayers]{};

  // Layer-6 vit_merger (`MiniCPMV4_7ViTWindowAttentionMerger`)
  const void* vm_pre_ln_w_{nullptr};
  const void* vm_pre_ln_b_{nullptr};
  const void* vm_lin1_w_{nullptr};
  const void* vm_lin1_b_{nullptr};
  const void* vm_lin2_w_{nullptr};
  const void* vm_lin2_b_{nullptr};
  const void* vm_ln1_w_{nullptr};
  const void* vm_ln1_b_{nullptr};
  const void* vm_q_w_{nullptr};
  const void* vm_q_b_{nullptr};
  const void* vm_k_w_{nullptr};
  const void* vm_k_b_{nullptr};
  const void* vm_v_w_{nullptr};
  const void* vm_v_b_{nullptr};
  const void* vm_o_w_{nullptr};
  const void* vm_o_b_{nullptr};

  // Final Resampler (2x2 merge -> 2048)
  const void* res_pre_ln_w_{nullptr};
  const void* res_pre_ln_b_{nullptr};
  const void* res_lin1_w_{nullptr};
  const void* res_lin1_b_{nullptr};
  const void* res_lin2_w_{nullptr};
  const void* res_lin2_b_{nullptr};

#if GLITTER_HAS_CUDA
  void* d_work_slab_{nullptr};
  std::size_t work_bytes_{0};
  void* d_hd_out_{nullptr};
  std::size_t hd_out_bytes_{0};
#endif
};

// ── 4. MiniCPMTTS 20L Llama-768 Acoustic LM (`tts.*`, CUDA-Graphed K=1!) ───

class MiniCpmTtsHead {
 public:
  static constexpr std::uint32_t kNumLayers = 20u;
  static constexpr std::uint32_t kHidden = 768u;
  static constexpr std::uint32_t kInter = 3072u;
  static constexpr std::uint32_t kNumHeads = 12u;
  static constexpr std::uint32_t kHeadDim = 64u;
  static constexpr std::uint32_t kNumAudioTokens = 6562u;
  static constexpr std::uint32_t kAudioEosToken = 6561u;
  static constexpr std::uint32_t kNumTextTokens = 248144u;
  static constexpr std::uint32_t kAudioBosToken = 248100u;
  static constexpr std::uint32_t kTextEosToken = 248101u;
  static constexpr std::uint32_t kMaxCtx = 4096u;
  static constexpr float kRopeTheta = 10000.0f;
  static constexpr float kRmsEps = 1e-5f;

  MiniCpmTtsHead() = default;
  ~MiniCpmTtsHead();

  [[nodiscard]] bool load(const GlitFile& gf, const std::byte* payload_slab,
                          std::string* err_out = nullptr);
  void release();
  void reset() noexcept {
    kv_len_ = 0u;
#if GLITTER_HAS_CUDA
    recent_codes_.clear();
#endif
  }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool has_spk_projector() const noexcept { return proj_spk_1_w_ != nullptr; }
  [[nodiscard]] std::uint32_t kv_len() const noexcept { return kv_len_; }

  /// Generate 25 Hz Step-Audio2 acoustic codec tokens (`0..6560`, stop on `6561`) matching
  /// upstream layout `[spk_embeds | emb_text + L2Norm(proj_semantic(llm_hidden)) | text_eos? | audio_bos]`.
  [[nodiscard]] bool generate_codes(const std::vector<std::uint32_t>& text_ids,
                                    const void* d_llm_hidden_bf16, std::uint32_t max_audio_tokens,
                                    float temperature, std::vector<std::uint32_t>& codes_out,
                                    void* stream, std::string* err_out = nullptr,
                                    const void* d_spk_hidden_bf16 = nullptr,
                                    std::uint32_t n_spk_tokens = 0u,
                                    bool end_of_turn = true,
                                    std::uint32_t min_audio_tokens = 0u,
                                    std::uint32_t top_k = 20u,
                                    float top_p = 0.7f,
                                    float repetition_penalty = 1.05f);

 private:
  struct LayerPtrs {
    const void* in_norm{nullptr};
    const void* q_w{nullptr};
    const void* k_w{nullptr};
    const void* v_w{nullptr};
    const void* o_w{nullptr};
    const void* post_norm{nullptr};
    const void* gate_w{nullptr};
    const void* up_w{nullptr};
    const void* down_w{nullptr};
  };

  bool loaded_{false};
  std::uint32_t kv_len_{0u};
  const void* emb_text_{nullptr};
  const void* emb_code_{nullptr};
  const void* head_code_{nullptr};
  const void* proj_sem_1_w_{nullptr};
  const void* proj_sem_1_b_{nullptr};
  const void* proj_sem_2_w_{nullptr};
  const void* proj_sem_2_b_{nullptr};
  const void* proj_spk_1_w_{nullptr};
  const void* proj_spk_1_b_{nullptr};
  const void* proj_spk_2_w_{nullptr};
  const void* proj_spk_2_b_{nullptr};
  const void* final_norm_{nullptr};
  LayerPtrs layers_[kNumLayers]{};

#if GLITTER_HAS_CUDA
  std::uint64_t rng_step_{1u};
  std::vector<std::uint32_t> recent_codes_{};
  void* d_kv_slab_{nullptr};
  void* d_k_cache_[kNumLayers]{};
  void* d_v_cache_[kNumLayers]{};
  void* d_work_slab_{nullptr};
  void* h_pinned_{nullptr};
  void* decode_graph_{nullptr};
  bool decode_graph_failed_{false};
  std::uint32_t decode_warmup_{0u};
#endif
};

// ── 5. Full-Duplex 1.0 s TDM Session State Machine (`OmniAgent-Flow`) ───────

struct DuplexUnitResult {
  bool is_listen{true};
  bool end_of_turn{false};
  float p_speak{0.0f};
  std::uint32_t unit_index{0};
  std::string text;
  std::vector<std::uint32_t> text_tokens;
  std::vector<std::uint32_t> audio_codes;
  double vision_ms{0.0};
  double audio_ms{0.0};
  double prefill_ms{0.0};
  double decode_ms{0.0};
  double tts_ms{0.0};
};

class FullDuplexSession {
 public:
  void reset() noexcept {
    unit_idx_ = 0u;
    speaking_ = false;
    interrupted_ = false;
    has_broken_unit_ = false;
    remaining_force_listen_ = 0u;
    canvas_.reset();
  }
  void set_force_listen_count(std::uint32_t n) noexcept { remaining_force_listen_ = n; }
  void trigger_barge_in() noexcept {
    interrupted_ = true;
    speaking_ = false;
    // Immediately yield the floor for the incoming interrupt tick so the model listens
    // to the user's barge-in speech rather than blurting out a trailing word.
    if (remaining_force_listen_ < 1u) remaining_force_listen_ = 1u;
  }
  void clear_barge_in() noexcept { interrupted_ = false; }
  void mark_broken_unit_open() noexcept { has_broken_unit_ = true; }
  void mark_broken_unit_closed() noexcept { has_broken_unit_ = false; }

  [[nodiscard]] bool is_speaking() const noexcept { return speaking_; }
  [[nodiscard]] bool is_interrupted() const noexcept { return interrupted_; }
  [[nodiscard]] bool has_broken_unit() const noexcept { return has_broken_unit_; }
  [[nodiscard]] std::uint32_t remaining_force_listen() const noexcept {
    return remaining_force_listen_;
  }
  [[nodiscard]] std::uint32_t unit_index() const noexcept { return unit_idx_; }
  [[nodiscard]] CanvasStreamPositions& canvas() noexcept { return canvas_; }

  /// Decide listen vs speak from raw logit pair `(logit_listen, logit_speak)` following
  /// official `cap_duplex.py`: `p_listen_scaled = softmax_listen * listen_prob_scale`,
  /// `p_speak = 1 / (1 + listen_prob_scale * exp(logit_listen - logit_speak))`, respecting
  /// `force_listen_count` and barge-in interruption!
  [[nodiscard]] bool decide_speak(float logit_listen, float logit_speak, float speak_threshold,
                                  float& p_speak_out, float listen_prob_scale = 1.0f) noexcept;
  void on_unit_complete(bool spoke, bool ended_turn) noexcept;

 private:
  std::uint32_t unit_idx_{0u};
  bool speaking_{false};
  bool interrupted_{false};
  bool has_broken_unit_{false};
  std::uint32_t remaining_force_listen_{0u};
  CanvasStreamPositions canvas_{};
};

}  // namespace glitter::minicpmo
