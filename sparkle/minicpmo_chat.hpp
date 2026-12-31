// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "glitter/sparkle.hpp"
#include "glitter/tool_choice_plan.hpp"
#include "minicpmo_tokenizer.hpp"

namespace glitter::minicpmo {

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct TokenLogprob {
  std::uint32_t token_id{0};
  bool has_logprob{false};
  float logprob{0.0f};
  std::uint32_t rank{1};
  std::vector<std::pair<std::uint32_t, float>> top_logprobs;
};

/// Generate a collision-free unique OpenAI/tool-call identifier (`chatcmpl-...`, `cmpl-...`, `call_...`).
[[nodiscard]] std::string make_unique_id(std::string_view prefix);

struct ContentPart {
  enum class Kind : std::uint8_t { Text = 0, Image = 1, Audio = 2 };
  Kind kind{Kind::Text};
  std::string text;
  std::string media_url;  // data URI, file path, or base64 audio/image
};

struct ChatMessage {
  std::string role;  // "system" | "developer" | "user" | "assistant" | "tool"
  std::string content;
  std::string reasoning_content;
  std::string name;
  std::string tool_call_id;
  std::vector<ToolCall> tool_calls;
  std::vector<ContentPart> parts;
};

/// Count trailing consecutive assistant turns that emitted identical tool call signatures
/// (same function names and canonical arguments with no intervening user message or different action).
[[nodiscard]] std::uint32_t count_consecutive_repeated_tool_calls(
    const std::vector<ChatMessage>& messages);

struct EncodeSegment {
  std::string text;
  bool allow_special{false};
};

/// Build MiniCPM-o 5.5 chat segments matching upstream `chat_template.jinja` verbatim.
/// Records up to two segment-boundary indices in `ckpt_seg_indices` (system+tools and stable history).
[[nodiscard]] std::vector<EncodeSegment> build_minicpmo_chat_segments(
    const std::vector<ChatMessage>& messages,
    const std::vector<std::string>& tool_schema_jsons,
    bool enable_thinking = false,
    bool add_generation_prompt = true,
    bool use_tts_template = false,
    std::vector<std::size_t>* ckpt_seg_indices = nullptr);

[[nodiscard]] std::vector<std::uint32_t> tokenize_minicpmo_segments(
    const MiniCpmoTokenizer& tok, const std::vector<EncodeSegment>& segments,
    const std::vector<std::size_t>* ckpt_seg_indices = nullptr,
    std::vector<std::uint32_t>* ckpt_tok_lens = nullptr);

/// Parse MiniCPM-o assistant output into `thinking_out`, `content_out`, and `tool_calls_out`.
void parse_minicpmo_turn(std::string_view raw, bool prefilled_think_open,
                         std::string& thinking_out, std::string& content_out,
                         std::vector<ToolCall>& tool_calls_out,
                         const std::vector<std::string>* tool_schema_jsons = nullptr,
                         std::string_view request_id = {});

/// KV-cache invariant decode-side `tool_choice` state machine (`none` / `required` / `named`).
class MiniCpmoToolChoiceState {
 public:
  MiniCpmoToolChoiceState(inkling::ToolChoiceMode mode, std::string_view forced_tool_name,
                          const MiniCpmoTokenizer& tok, bool start_in_thinking, bool skip_thinking);

  [[nodiscard]] inkling::ToolChoiceMode mode() const noexcept { return mode_; }
  [[nodiscard]] bool saw_tool_invoke() const noexcept { return saw_tool_invoke_; }

  void on_thinking_closed() noexcept;
  [[nodiscard]] bool next_forced_token(std::uint32_t& out_id) noexcept;
  void filter_candidates(std::vector<std::pair<float, std::uint32_t>>& topk,
                         bool in_thinking) const;
  [[nodiscard]] std::uint32_t step_suppress_token(bool in_thinking) const noexcept;
  [[nodiscard]] std::uint32_t intercept_sampled_token(std::uint32_t sampled_id,
                                                      bool in_thinking_before) noexcept;

 private:
  enum class State { Init, InThinking, PendingForce, Forcing, Done };

  std::uint32_t start_forcing() noexcept;

  inkling::ToolChoiceMode mode_{inkling::ToolChoiceMode::Auto};
  std::uint32_t think_close_id_{MiniCpmoTokenizer::kDefaultThinkCloseId};
  std::uint32_t tool_open_id_{MiniCpmoTokenizer::kDefaultToolCallOpenId};
  std::uint32_t im_end_id_{MiniCpmoTokenizer::kDefaultImEndId};
  std::uint32_t eot_id_{MiniCpmoTokenizer::kDefaultPadId};
  bool saw_tool_invoke_{false};
  State state_{State::Init};
  std::vector<std::uint32_t> force_seq_;
  std::size_t force_pos_{0};
};

/// Real-time OpenAI SSE streamer supporting both `/v1/chat/completions` (`chat.completion.chunk`,
/// `<think>...</think>`, XML `<tool_call>` blocks) and `/v1/completions` (`text_completion`).
class MiniCpmoSseStreamer {
 public:
  MiniCpmoSseStreamer(StreamSink sink, std::string model_id, bool start_in_thinking,
                      std::string completion_id = {}, bool is_text_completion = false,
                      bool ignore_eos = false, bool include_usage = true,
                      std::int64_t created_ts = 0,
                      const std::vector<std::string>* tool_schema_jsons = nullptr);

  bool on_token(std::uint32_t tok_id, std::string_view piece, const MiniCpmoTokenizer& tok,
                const TokenLogprob* lp = nullptr);
  bool emit_finish(std::string_view finish_reason, std::uint32_t prompt_tokens,
                   std::uint32_t completion_tokens, std::uint32_t cached_tokens,
                   std::string_view timing_json = {});
  bool emit_interrupted();

 private:
  bool emit_sse(const std::string& data_json);
  bool emit_delta(const char* field, std::string_view text, const MiniCpmoTokenizer* tok = nullptr,
                  const TokenLogprob* lp = nullptr);
  bool emit_text_chunk(std::string_view text, const MiniCpmoTokenizer* tok = nullptr,
                       const TokenLogprob* lp = nullptr);
  bool flush_utf8(const char* field, std::string_view piece, const MiniCpmoTokenizer* tok = nullptr,
                  const TokenLogprob* lp = nullptr);
  bool flush_content_or_tags(std::string_view text, const MiniCpmoTokenizer* tok = nullptr,
                             const TokenLogprob* lp = nullptr);
  bool flush_tool_xml();

  StreamSink sink_;
  std::string model_id_;
  std::string completion_id_;
  std::int64_t created_ts_{0};
  bool is_text_completion_{false};
  bool ignore_eos_{false};
  bool include_usage_{true};
  std::vector<std::string> tool_schema_jsons_;
  bool sent_role_{false};
  bool in_thinking_{false};
  bool in_tool_call_{false};
  int tool_idx_{-1};
  std::string tool_buf_;
  std::string tag_carry_;
  std::string utf8_carry_;
  std::size_t text_offset_{0};
};

}  // namespace glitter::minicpmo
