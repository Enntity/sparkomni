// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "copy_drafter.hpp"
#include "dspark_minicpmo.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/tool_choice_plan.hpp"
#include "kernels_minicpmo.hpp"
#include "minicpmo_chat.hpp"
#include "minicpmo_tokenizer.hpp"
#include "omni_minicpmo.hpp"

namespace glitter::minicpmo {

struct MiniCpmoConfig {
  std::uint32_t num_hidden_layers{40u};
  std::uint32_t hidden_size{2048u};
  std::uint32_t vocab_size{248168u};
  std::uint32_t bos_token_id{248045u};
  std::uint32_t eos_token_id{248046u};
  std::uint32_t pad_token_id{248044u};

  std::uint32_t linear_num_key_heads{16u};
  std::uint32_t linear_num_value_heads{32u};
  std::uint32_t linear_head_dim{128u};
  std::uint32_t linear_conv_kernel{4u};

  std::uint32_t num_attention_heads{16u};
  std::uint32_t num_key_value_heads{2u};
  std::uint32_t attn_head_dim{256u};
  std::uint32_t attn_rotary_dim{64u};
  float rope_theta{10000000.0f};
  float rms_norm_eps{1e-6f};

  std::uint32_t num_experts{256u};
  std::uint32_t num_experts_per_tok{8u};
  std::uint32_t moe_intermediate_size{512u};
  std::uint32_t shared_expert_intermediate_size{512u};

  bool dense_is_nvfp4{true};
  bool lm_head_is_fp8{true};
  bool default_thinking{false};
  std::uint32_t max_ctx{262144u};
  std::uint32_t bg_max_ctx{32768u};
  std::uint32_t aux_max_ctx{32768u};
  std::uint32_t slot_max_ctx{32768u};
  std::uint32_t max_concurrent{8u};
  std::uint32_t prefill_chunk{16384u};

  [[nodiscard]] bool is_full_attn(std::uint32_t layer) const noexcept {
    return (layer % 4u) == 3u;
  }
  [[nodiscard]] std::uint32_t gdn_key_dim() const noexcept {
    return linear_num_key_heads * linear_head_dim;
  }
  [[nodiscard]] std::uint32_t gdn_val_dim() const noexcept {
    return linear_num_value_heads * linear_head_dim;
  }
  [[nodiscard]] std::uint32_t gdn_conv_dim() const noexcept {
    return 2u * gdn_key_dim() + gdn_val_dim();
  }
  [[nodiscard]] std::uint32_t attn_q_dim() const noexcept {
    return num_attention_heads * attn_head_dim;
  }
  [[nodiscard]] std::uint32_t attn_kv_dim() const noexcept {
    return num_key_value_heads * attn_head_dim;
  }
};

struct GenerateParams {
  std::uint32_t max_tokens{512u};
  float temperature{0.0f};
  float top_p{0.95f};
  std::uint32_t top_k{40u};
  float presence_penalty{0.0f};
  float frequency_penalty{0.0f};
  float repetition_penalty{1.0f};
  std::uint64_t seed{0u};
  bool enable_thinking{false};
  bool skip_thinking{false};
  std::uint32_t thinking_token_budget{0u};
  bool use_tts_template{false};
  int kv_bank{0};  // 0 = FG, 1 = BG, 2 = Aux/SystemOne
  std::uint32_t prefill_chunk_override{0u};
  bool disable_dspark{false};
  std::uint32_t dspark_verify_rows{0u};  // 0 = adaptive confidence schedule (2..15)
  float dspark_conf_threshold{0.20f};
  std::vector<std::string> tool_schema_jsons;
  inkling::ToolChoiceMode tool_choice_mode{inkling::ToolChoiceMode::Auto};
  std::string forced_tool_name;
  std::unordered_map<std::uint32_t, float> logit_bias;

  bool ignore_eos{false};
  bool raw_completion{false};
  std::uint32_t min_tokens{0u};
  std::vector<std::string> stop_sequences;
  std::string cache_salt;
  std::string request_id;
  bool return_logprobs{false};
  std::uint32_t top_logprobs{0u};
  bool return_prompt_logprobs{false};
  std::uint32_t prompt_top_logprobs{0u};

  std::uint32_t vision_max_slice_nums{9u};
  // Optional raw multimodal attachments aligned to prompt placeholders
  struct RawImage {
    const std::uint8_t* rgb{nullptr};
    std::uint32_t width{0};
    std::uint32_t height{0};
  };
  struct RawAudio {
    const float* pcm_16k{nullptr};
    std::size_t num_samples{0};
  };
  std::vector<RawImage> images;
  std::vector<RawAudio> audios;

  std::function<bool(std::uint32_t, std::string_view)> on_token;
  std::function<bool(std::uint32_t, std::string_view, const TokenLogprob*)> on_token_lp;
  std::function<void()> on_quantum_yield;
  std::function<bool()> should_cancel;
};

struct GenerateResult {
  std::string content;
  std::string thinking;
  std::string raw_output;
  std::vector<ToolCall> tool_calls;
  std::vector<std::uint32_t> generated_ids;
  std::vector<TokenLogprob> token_logprobs;
  std::vector<TokenLogprob> prompt_logprobs;
  std::string finish_reason{"stop"};
  std::uint32_t prompt_tokens{0};
  std::uint32_t cached_tokens{0};
  std::uint32_t completion_tokens{0};
  int kv_bank{0};
  double prefill_ms{0.0};
  double decode_ms{0.0};
  double tok_per_sec{0.0};
  double vision_ms{0.0};
  double audio_ms{0.0};

  // DSpark-15 / CopyDrafter telemetry
  std::uint32_t spec_steps{0};
  std::uint32_t spec_accepted_tokens{0};
  std::uint32_t copy_steps{0};
  double spec_avg_accept{0.0};
  double spec_avg_verify_k{0.0};
  double dspark_propose_ms{0.0};
  double dspark_verify_ms{0.0};
};

class MiniCpmoEngine {
 public:
  static constexpr int kMaxBanks = 16;
  static constexpr std::uint32_t kMaxVerifyK = 16u;
  static constexpr std::uint32_t kTopKCap = 64u;
  static constexpr std::uint32_t kMaxAttnSplits = 48u;
  static constexpr std::uint32_t kNumGdnLayers = 30u;
  static constexpr std::uint32_t kNumFullLayers = 10u;
  static constexpr std::uint32_t kMaxSparseSelBlks = 2048u;  // up to 2,048 * 8 = 16,384 exact tokens
  static constexpr std::uint32_t kSmq2MaxBlks = 32768u;      // 32,768 * 8 = 262,144 tokens

  /// CPU-decoded multimodal media attachments (safe to build concurrently on HTTP threads).
  struct DecodedChatMedia {
    struct OwnedImage {
      std::vector<std::uint8_t> rgb;
      std::uint32_t width{0};
      std::uint32_t height{0};
    };
    std::vector<OwnedImage> images;
    std::vector<std::vector<float>> audios;
  };

  /// Ready-to-prefill prompt produced by `prepare_chat_prompt` or `prepare_raw_prompt`.
  struct PreparedPrompt {
    std::vector<std::uint32_t> prompt_ids;
    std::vector<std::uint32_t> ckpt_lens;
    CanvasPos3D canvas_pos;
    bool has_canvas_pos{false};
    std::vector<std::int32_t> mm_map;
    std::vector<std::uint8_t> mm_feats_host_bf16;
    bool start_in_thinking{false};
    double vision_ms{0.0};
    double audio_ms{0.0};
  };

  /// Per-request continuous-batching execution state managed by the concurrent scheduler.
  struct ActiveGenState {
    enum class Phase { Prefill, Decode, Done };
    int bank{-1};
    Phase phase{Phase::Prefill};
    PreparedPrompt prep;
    GenerateParams params;
    GenerateResult out;
    void* d_mm_feats{nullptr};

    std::uint32_t prefill_cur{0};
    std::size_t next_ckpt_idx{0};
    bool want_dspark_ctx{false};
    bool has_prev_chunk_norm{false};
    std::vector<std::uint16_t> prev_chunk_last_norm_bf16;
    float last_lse{0.0f};

    std::uint32_t next_tok{0};
    std::uint64_t rng{0x9E3779B97F4A7C15ull};
    std::unique_ptr<MiniCpmoToolChoiceState> tc_state;
    DualSamCopyDrafter copy_drafter;
    bool in_thinking{false};
    bool forced_think_close{false};
    std::uint32_t think_toks{0};
    bool hit_stop{false};
    bool cancelled{false};
    bool can_spec{false};
    std::uint32_t verify_k_sum{0};
    std::chrono::steady_clock::time_point t_prefill0;
    std::chrono::steady_clock::time_point t_dec0;

    ActiveGenState() = default;
    ~ActiveGenState();
    ActiveGenState(const ActiveGenState&) = delete;
    ActiveGenState& operator=(const ActiveGenState&) = delete;
  };

  MiniCpmoEngine() = default;
  ~MiniCpmoEngine();
  MiniCpmoEngine(const MiniCpmoEngine&) = delete;
  MiniCpmoEngine& operator=(const MiniCpmoEngine&) = delete;

  [[nodiscard]] bool load(const std::string& glit_path, const std::string& tokenizer_path,
                          WeightArena& arena, std::uint32_t max_ctx, std::uint32_t prefill_chunk,
                          std::string* err_out = nullptr, const std::string& dspark_path = {},
                          std::uint32_t bg_max_ctx = 32768u, std::uint32_t aux_max_ctx = 32768u,
                          void* stream = nullptr, std::uint32_t max_concurrent = 8u,
                          std::uint32_t slot_max_ctx = 32768u);

  void unload() noexcept;
  void reset_cache(void* stream, int bank = -1);

  /// Decode base64/file images & audio from `messages` on CPU (thread-safe, no GPU lock needed).
  [[nodiscard]] static bool decode_chat_media(const std::vector<ChatMessage>& messages,
                                              DecodedChatMedia& media_out,
                                              std::string* err_out = nullptr);

  /// Encode any multimodal inputs on GPU and tokenize `messages` into a `PreparedPrompt`.
  [[nodiscard]] bool prepare_chat_prompt(const std::vector<ChatMessage>& messages,
                                         const DecodedChatMedia* pre_decoded,
                                         const GenerateParams& params, PreparedPrompt& prep_out,
                                         void* stream, std::string* err_out = nullptr);

  /// Tokenize a raw text prompt into a `PreparedPrompt`.
  [[nodiscard]] bool prepare_raw_prompt(std::string_view prompt, PreparedPrompt& prep_out,
                                        std::string* err_out = nullptr,
                                        bool add_special_tokens = true) const;

  /// Build a `PreparedPrompt` directly from caller-supplied token IDs.
  [[nodiscard]] bool prepare_token_ids_prompt(const std::vector<std::uint32_t>& ids,
                                              PreparedPrompt& prep_out,
                                              std::string* err_out = nullptr) const;

  /// Query bank capacity and exact longest prefix cache match (live + checkpoints) for routing.
  [[nodiscard]] std::uint32_t bank_max_ctx(int bank) const noexcept;
  [[nodiscard]] std::size_t bank_prefix_match_len(
      int bank, const std::vector<std::uint32_t>& prompt_ids,
      std::string_view cache_salt = {}) const noexcept;

  /// Bind a prepared request onto `bank`, restoring best KV prefix and staging multimodal feats.
  [[nodiscard]] bool begin_active_gen(int bank, PreparedPrompt&& prep, const GenerateParams& params,
                                      ActiveGenState& st, void* stream,
                                      std::string* err_out = nullptr);

  /// Advance one chunk of prefill (up to `chunk_sz` tokens); transitions to `Decode` or `Done`.
  [[nodiscard]] bool step_active_prefill(ActiveGenState& st, std::uint32_t chunk_sz, void* stream,
                                         std::string* err_out = nullptr);

  /// Advance one single-slot decode step (CUDA-graphed DSpark-15 / CopyDrafter / K=1).
  [[nodiscard]] bool step_active_decode_single(ActiveGenState& st, void* stream,
                                               std::string* err_out = nullptr);

  /// Advance ONE true batched multi-slot decode pass across `B` (`<= kMaxBanks`) active requests!
  [[nodiscard]] bool step_active_decode_batched(ActiveGenState** batch, std::uint32_t B,
                                                void* stream, std::string* err_out = nullptr);

  /// Finalize a completed or cancelled `ActiveGenState` (flushes GDN commit & parses tool calls).
  void finish_active_gen(ActiveGenState& st, void* stream);

  [[nodiscard]] bool chat(const std::vector<ChatMessage>& messages, const GenerateParams& params,
                          GenerateResult& out, void* stream, std::string* err_out = nullptr);

  [[nodiscard]] bool generate_prompt(std::string_view prompt, const GenerateParams& params,
                                     GenerateResult& out, void* stream,
                                     std::string* err_out = nullptr);

  [[nodiscard]] bool generate_ids(const std::vector<std::uint32_t>& prompt_ids,
                                  const GenerateParams& params, GenerateResult& out, void* stream,
                                  std::string* err_out = nullptr,
                                  const std::vector<std::uint32_t>* ckpt_lens = nullptr,
                                  bool start_in_thinking = false,
                                  const CanvasPos3D* canvas_pos = nullptr,
                                  const void* mm_feats_bf16 = nullptr,
                                  const std::vector<std::int32_t>* mm_map = nullptr);

  /// Parity/debug helper: prefill `ids` on `bank` and read back exact last-token BF16 logits.
  [[nodiscard]] bool forward_logits(const std::vector<std::uint32_t>& ids, int bank,
                                    std::vector<float>& logits_out, void* stream,
                                    std::string* err_out = nullptr);

  /// Initialize full-duplex session on Bank 0 with system prompt and optional `force_listen_count`.
  [[nodiscard]] bool duplex_prepare(std::string_view system_prompt,
                                    std::uint32_t force_listen_count, void* stream,
                                    std::string* err_out = nullptr);

  /// Full-duplex 1.0 s TDM step (Bank 0): encodes optional audio + RGB frames simultaneously in
  /// the official slot protocol (`<unit> <user_video_slot> <user_audio_slot> <ai_spoken_slot>`),
  /// runs listen/speak decision & spoken generation (capturing LLM hidden states), and optionally
  /// synthesizes 25 Hz TTS acoustic codes.
  [[nodiscard]] bool duplex_step(const float* audio_pcm_16k, std::size_t audio_samples,
                                 const std::uint8_t* frame_rgb, std::uint32_t frame_w,
                                 std::uint32_t frame_h, std::uint32_t max_speak_tokens,
                                 float speak_threshold, bool generate_tts_codes,
                                 DuplexUnitResult& res_out, void* stream,
                                 std::string* err_out = nullptr, float listen_prob_scale = 1.0f);

  void duplex_reset(void* stream);
  void duplex_barge_in() noexcept { duplex_.trigger_barge_in(); }

  // Direct omnimodal accessors
  [[nodiscard]] WhisperAudioEncoder& audio_encoder() noexcept { return audio_; }
  [[nodiscard]] MiniCpmVisionEncoder& vision_encoder() noexcept { return vision_; }
  [[nodiscard]] MiniCpmTtsHead& tts_head() noexcept { return tts_; }

  // Introspection
  [[nodiscard]] const MiniCpmoConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const MiniCpmoTokenizer& tokenizer() const noexcept { return tok_; }
  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] std::size_t kv_bytes() const noexcept { return kv_bytes_; }
  [[nodiscard]] std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }
  [[nodiscard]] int kv_bank_count() const noexcept { return num_banks_; }
  [[nodiscard]] std::uint32_t bg_kv_max_ctx() const noexcept { return cfg_.bg_max_ctx; }
  [[nodiscard]] std::uint32_t aux_kv_max_ctx() const noexcept { return cfg_.aux_max_ctx; }
  [[nodiscard]] bool dspark_loaded() const noexcept { return dspark_.loaded(); }
  [[nodiscard]] std::size_t dspark_bytes() const noexcept { return dspark_.total_bytes(); }
  [[nodiscard]] bool audio_loaded() const noexcept { return audio_.loaded(); }
  [[nodiscard]] bool vision_loaded() const noexcept { return vision_.loaded(); }
  [[nodiscard]] bool tts_loaded() const noexcept { return tts_.loaded(); }
  [[nodiscard]] bool fp8_lm_head() const noexcept { return cfg_.lm_head_is_fp8; }
  [[nodiscard]] bool prefill_mxfp8() const noexcept { return prefill_mxfp8_; }
  [[nodiscard]] bool cuda_graphs_enabled() const noexcept { return allow_cuda_graphs_; }
  [[nodiscard]] const char* attention_mode() const noexcept {
    if (use_bf16_attn_) return "bf16";
    if (force_dense_prefill_ && force_dense_decode_) return "dense_fp8";
    if (force_dense_prefill_) return "dense_prefill_smq2_decode_fp8";
    if (force_dense_decode_) return "smq2_prefill_dense_decode_fp8";
    return "smq2_fp8";
  }

 private:
  struct LayerWeights {
    bool is_full{false};
    std::uint32_t gdn_idx{0};
    std::uint32_t full_idx{0};

    const void* input_norm{nullptr};
    const void* post_attn_norm{nullptr};

    // GDN
    Nvfp4LinearView gdn_qkvz{};
    const void* gdn_ba_w{nullptr};
    const void* gdn_conv_w{nullptr};
    const float* gdn_a_log{nullptr};
    const float* gdn_dt_bias{nullptr};
    const void* gdn_norm_w{nullptr};
    Nvfp4LinearView gdn_out{};

    // FullAttn
    Nvfp4LinearView attn_qkv{};
    const void* attn_q_norm{nullptr};
    const void* attn_k_norm{nullptr};
    Nvfp4LinearView attn_o{};

    // MoE
    const void* moe_router{nullptr};
    const std::uint8_t* moe_router_fp8{nullptr};    // [E, H] row-wise FP8 E4M3 (load-time quant)
    const float* moe_router_sc{nullptr};            // [E] FP32 row scales
    const std::uint8_t* moe_router_fp4_q{nullptr};  // [E, H/2] per-row-s2 NVFP4 (load-time quant)
    const std::uint8_t* moe_router_fp4_s{nullptr};  // [E, H/16] linear UE4M3 scales
    const float* moe_router_fp4_s2{nullptr};        // [E] FP32 per-row s2
    const void* moe_sh_gate_w{nullptr};
    Nvfp4LinearView moe_sh_gate{};
    Nvfp4LinearView moe_sh_up{};
    Nvfp4LinearView moe_sh_gate_up{};  // Merged [2*I, H] NVFP4 for single-GEMM prefill!
    float moe_sh_scale_g{1.0f};
    float moe_sh_scale_u{1.0f};
    Nvfp4LinearView moe_sh_down{};
    MoeRoutedLayerPtrs moe_routed{};
  };

  struct PrefixCheckpoint {
    std::vector<std::uint32_t> tokens;
    std::string cache_salt;
    std::uint32_t rope_pos{0};
    void* d_gdn_snapshot{nullptr};  // 30L GDN H + conv state (~33.75 MiB)
    std::uint64_t last_used{0};
  };

  struct KvBankState {
    std::uint32_t max_ctx{0};
    std::uint32_t seq_len{0};
    std::uint32_t rope_pos{0};
    std::vector<std::uint32_t> cached_tokens;
    std::string cache_salt;

    void* d_kv_slab{nullptr};
    void* d_k_cache[kNumFullLayers]{};
    void* d_v_cache[kNumFullLayers]{};

    // Persistent incremental FP8 KV shadow + Q2_g32 / K_mean4 SMQ2-8 index (O(L) long-ctx attention)
    void* d_fp8_kv_slab{nullptr};
    std::uint32_t fp8_valid_len{0};
    std::uint32_t quest_valid_len{0};
    AttnFp8BankLayerView fp8_layers[kNumFullLayers]{};

    void* d_gdn_slab{nullptr};
    std::size_t gdn_state_bytes{0};
    void* d_gdn_h[kNumGdnLayers]{};
    float* d_gdn_conv[kNumGdnLayers]{};

    void* d_stage_slab{nullptr};
    void* d_stage_qkv[kNumGdnLayers]{};
    float* d_stage_gb[kNumGdnLayers]{};
    GdnCommitLayerDesc commit_descs[kNumGdnLayers]{};
    std::uint32_t pending_gdn_commit{0};

    std::vector<PrefixCheckpoint> checkpoints;
    std::uint64_t ckpt_clock{0};

    // Per-K full-40-layer CUDA graphs (`K = 1..15`)
    void* decode_graphs[kMaxVerifyK + 1]{};
    bool decode_graph_failed[kMaxVerifyK + 1]{};
    std::uint32_t decode_warmup[kMaxVerifyK + 1]{};
  };

  [[nodiscard]] bool init_runtime_buffers(void* stream, std::string* err_out);
  void flush_pending_gdn_commit(int bank, void* stream);
  void save_prefix_checkpoint(int bank, void* stream);
  void try_restore_best_prefix(int bank, const std::vector<std::uint32_t>& prompt_ids,
                               std::string_view cache_salt, bool skip_cache, void* stream);

  [[nodiscard]] bool prefill_range(
      int bank, const std::vector<std::uint32_t>& ids, std::uint32_t start_idx,
      std::uint32_t count, std::uint32_t chunk_sz, bool need_last_logits, bool feed_dspark_ctx,
      const CanvasPos3D* canvas_pos, const void* mm_feats_bf16,
      const std::vector<std::int32_t>* h_mm_map, void* stream,
      const std::function<void()>& yield_cb, const std::function<bool()>& cancel_cb,
      std::string* err_out, bool force_dense_override = false,
      std::vector<TokenLogprob>* prompt_lps_out = nullptr, std::uint32_t prompt_top_k = 0u,
      bool* has_prev_norm = nullptr, std::vector<std::uint16_t>* prev_norm_bf16 = nullptr,
      float* last_lse_out = nullptr);

  void emit_decode_or_verify_step(int bank, std::uint32_t K, bool is_verify, void* stream,
                                  bool exact_full_logits = false);
  [[nodiscard]] bool run_decode_or_verify_step(int bank, const std::uint32_t* tokens,
                                               std::uint32_t K, bool is_verify,
                                               std::uint32_t suppress_tok, void* stream,
                                               std::string* err_out, bool exact_logprob = false,
                                               float* lse_out = nullptr);
  [[nodiscard]] bool run_batched_decode_step(const int* banks, const std::uint32_t* tokens,
                                             const std::uint32_t* suppress_toks, std::uint32_t B,
                                             void* stream, std::string* err_out);
  [[nodiscard]] TokenLogprob build_token_logprob(std::uint32_t tok_id, float lse,
                                                 const TopKEntry* row_topk,
                                                 std::uint32_t top_k_count, void* stream) const;
  [[nodiscard]] bool emit_active_token(ActiveGenState& st, std::uint32_t tok_id,
                                       const TokenLogprob* lp = nullptr);

  std::uint32_t sample_from_topk(const TopKEntry* row_topk, const GenerateParams& params,
                                 const std::vector<std::uint32_t>& gen_history,
                                 const MiniCpmoToolChoiceState* tc_state, bool in_thinking,
                                 std::uint64_t& rng_state,
                                 bool suppress_stop = false) const;

  MiniCpmoConfig cfg_{};
  MiniCpmoTokenizer tok_{};
  MiniCpmoDsparkDrafter dspark_{};
  WhisperAudioEncoder audio_{};
  MiniCpmVisionEncoder vision_{};
  MiniCpmTtsHead tts_{};
  FullDuplexSession duplex_{};
  DualSamCopyDrafter copy_drafter_{};

  bool loaded_{false};
  bool allow_cuda_graphs_{true};
  bool gdn_h_bf16_{true};
  bool use_bf16_attn_{false};
  bool force_dense_prefill_{false};
  bool force_dense_decode_{false};
  int num_banks_{1};
  std::size_t weight_bytes_{0};
  std::size_t kv_bytes_{0};
  std::size_t scratch_bytes_{0};

  const void* embed_tokens_{nullptr};
  const void* final_norm_{nullptr};
  const void* lm_head_w_{nullptr};
  const float* lm_head_row_scales_{nullptr};
  std::vector<LayerWeights> layers_;
  bool prefill_mxfp8_{false};

#if GLITTER_HAS_CUDA
  void* d_aux_slab_{nullptr};       // Swizzled NVFP4 scales + MoE ptr tables + Q2 LM head
  void* d_scratch_slab_{nullptr};   // Shared prefill + decode + verify activations
  void* h_pinned_io_{nullptr};      // Pinned step header + TopK readback

  // Wave 5E-8 Q2-exact LM head buffers
  std::uint32_t* d_q2_codes_{nullptr};
  void* d_q2_scales_{nullptr};
  int* d_q2_row_max_{nullptr};
  std::uint32_t* d_q2_cand_count_{nullptr};
  std::uint32_t* d_q2_cand_ids_{nullptr};

  // Scratch sub-pointers
  std::uint32_t* d_tok_ids_{nullptr};
  std::uint32_t* d_pos_t_{nullptr};
  std::uint32_t* d_pos_h_{nullptr};
  std::uint32_t* d_pos_w_{nullptr};
  std::int32_t* d_mm_map_{nullptr};
  std::uint32_t* d_step_pos_{nullptr};           // [2]: kv_pos0, rope_pos0
  std::uint32_t* d_fuse_commit_dev_{nullptr};    // [1]: pending accepted count
  std::uint32_t* d_suppress_tok_{nullptr};       // [1]

  void* d_hidden_{nullptr};          // [chunk, 2048]
  void* d_normed_{nullptr};          // [chunk, 2048]
  void* d_sub_out_{nullptr};         // [chunk, 2048]
  void* d_proj_big_{nullptr};        // [chunk, 12288] (GDN qkvz or FullAttn qkv)
  void* d_qkv_conv_{nullptr};        // [chunk, 8192]
  void* d_z_or_q_{nullptr};          // [chunk, 4096] (GDN z / FullAttn Q)
  void* d_gdn_raw_or_gate_{nullptr}; // [chunk, 4096] (GDN raw / FullAttn gate)
  void* d_attn_o_raw_{nullptr};      // [chunk, 4096]
  void* d_sh_gate_{nullptr};         // [chunk, 512]
  void* d_sh_up_{nullptr};           // [chunk, 512]
  void* d_sh_out_{nullptr};          // [chunk, 2048]
  float* d_gdn_gates_{nullptr};      // [chunk, 64]
  float* d_gdn_h_f32_tmp_{nullptr};  // [32, 128, 128]
  float* d_router_logits_{nullptr};  // [chunk, 256]
  std::uint32_t* d_topk_ids_{nullptr};   // [chunk, 8]
  float* d_topk_weights_{nullptr};       // [chunk, 8]

  // NVFP4 prefill quant scratch
  std::uint8_t* d_act_fp4_{nullptr};
  std::uint8_t* d_act_sf_swz_{nullptr};
  std::uint8_t* d_aux_fp4_{nullptr};
  std::uint8_t* d_aux_sf_swz_{nullptr};

  // MoE prefill W4A4 + decode TC3 scratch
  std::uint8_t* d_moe_a_q_{nullptr};
  std::uint8_t* d_moe_a_sc_{nullptr};
  std::uint8_t* d_moe_act_q_{nullptr};
  std::uint8_t* d_moe_act_sc_{nullptr};
  void* d_moe_down_out_{nullptr};     // [chunk * 8, 2048] BF16 (also TC3 slots)
  int* d_moe_offsets_{nullptr};       // [257]
  int* d_moe_sorted_tok_{nullptr};    // [chunk * 8]
  int* d_moe_tok_to_perm_{nullptr};   // [chunk * 8]
  std::uint32_t* d_moe_tile_desc_{nullptr};
  std::uint32_t* d_moe_tile_cnt_{nullptr};
  std::uint32_t* d_tc3_ws_{nullptr};
  void* d_tc3_act_{nullptr};          // [(64*8 + 64), 512] BF16

  // FullAttn SMQ2-8 selection scratch + Split-K decode scratch
  std::uint16_t* d_attn_blk_lists_{nullptr};
  std::uint16_t* d_attn_blk_counts_{nullptr};
  float* d_attn_blk_mc_weight_{nullptr};          // [max_q_tiles16, nkv]
  std::uint16_t* d_decode_blk_scores_{nullptr};   // [kMaxVerifyK, nkv, 32768, 8] FP16
  int* d_decode_head_max_{nullptr};               // [kMaxVerifyK, nkv, 8] ordered FP32 atomicMax
  float* d_split_o_{nullptr};                     // [16, 2, 48, 8, 256]
  float* d_split_ml_{nullptr};                    // [16, 2, 48, 8, 2]

  // DSpark 5-tap capture buffer `[chunk, 5 * 2048]` BF16 + TTS hidden capture `[512, 2048]` BF16
  void* d_dspark_taps_{nullptr};
  void* d_tts_hidden_cap_{nullptr};

  // Logits `[16, 248168]` BF16 + multi-row TopK + exact logprobs scratch
  void* d_logits_{nullptr};
  TopKEntry* d_topk_scratch_{nullptr};
  TopKEntry* d_topk_out_{nullptr};
  ExactLogprobRow* d_logprob_rows_{nullptr};
  std::uint32_t* d_logprob_targets_{nullptr};
  void* d_prev_norm_row_{nullptr};
#endif

  KvBankState banks_[kMaxBanks]{};
};

}  // namespace glitter::minicpmo
