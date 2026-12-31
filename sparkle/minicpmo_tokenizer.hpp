// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/bpe_tokenizer.hpp"

namespace glitter::minicpmo {

/// Zero-dependency HuggingFace `tokenizer.json` BPE tokenizer for MiniCPM-o 5.5
/// (248,168 vocab, Qwen3.5 byte-level BPE + full-duplex/audio/vision/TTS control tokens).
class MiniCpmoTokenizer {
 public:
  static constexpr std::uint32_t kDefaultVocabSize = 248168u;
  static constexpr std::uint32_t kDefaultPadId = 248044u;       // <|endoftext|>
  static constexpr std::uint32_t kDefaultImStartId = 248045u;   // <|im_start|>
  static constexpr std::uint32_t kDefaultImEndId = 248046u;     // <|im_end|>
  static constexpr std::uint32_t kDefaultToolCallOpenId = 248058u;
  static constexpr std::uint32_t kDefaultToolCallCloseId = 248059u;
  static constexpr std::uint32_t kDefaultThinkOpenId = 248068u;
  static constexpr std::uint32_t kDefaultThinkCloseId = 248069u;
  static constexpr std::uint32_t kDefaultDsparkMaskId = 248142u;

  [[nodiscard]] bool load(const std::string& tokenizer_json_path, std::string* err_out = nullptr);

  [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text,
                                                  bool allow_special = true) const;

  [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids,
                                   bool skip_special = true) const;
  [[nodiscard]] std::string decode_token(std::uint32_t id, bool skip_special = false) const;

  [[nodiscard]] bool id_for_token(std::string_view tok, std::uint32_t& out_id) const;
  [[nodiscard]] bool is_special_id(std::uint32_t id) const noexcept {
    return bpe_.is_special_id(id);
  }
  [[nodiscard]] std::size_t vocab_size() const noexcept {
    return bpe_.vocab_size() ? bpe_.vocab_size() : kDefaultVocabSize;
  }
  [[nodiscard]] bool loaded() const noexcept { return loaded_; }

  // Core chat & reasoning IDs
  [[nodiscard]] std::uint32_t eot_id() const noexcept { return eot_id_; }
  [[nodiscard]] std::uint32_t im_start_id() const noexcept { return im_start_id_; }
  [[nodiscard]] std::uint32_t im_end_id() const noexcept { return im_end_id_; }
  [[nodiscard]] std::uint32_t think_open_id() const noexcept { return think_open_id_; }
  [[nodiscard]] std::uint32_t think_close_id() const noexcept { return think_close_id_; }
  [[nodiscard]] std::uint32_t tool_call_open_id() const noexcept { return tool_call_open_id_; }
  [[nodiscard]] std::uint32_t tool_call_close_id() const noexcept { return tool_call_close_id_; }
  [[nodiscard]] std::uint32_t newline_id() const noexcept { return newline_id_; }
  [[nodiscard]] std::uint32_t unk_id() const noexcept { return unk_id_; }

  // Vision & canvas mRoPE structural IDs
  [[nodiscard]] std::uint32_t image_start_id() const noexcept { return image_start_id_; }
  [[nodiscard]] std::uint32_t image_end_id() const noexcept { return image_end_id_; }
  [[nodiscard]] std::uint32_t slice_start_id() const noexcept { return slice_start_id_; }
  [[nodiscard]] std::uint32_t slice_end_id() const noexcept { return slice_end_id_; }

  // Audio, TTS, & Full-Duplex TDM control IDs
  [[nodiscard]] std::uint32_t audio_placeholder_id() const noexcept { return audio_placeholder_id_; }
  [[nodiscard]] std::uint32_t unit_start_id() const noexcept { return unit_start_id_; }
  [[nodiscard]] std::uint32_t unit_end_id() const noexcept { return unit_end_id_; }
  [[nodiscard]] std::uint32_t listen_id() const noexcept { return listen_id_; }
  [[nodiscard]] std::uint32_t speak_id() const noexcept { return speak_id_; }
  [[nodiscard]] std::uint32_t interrupt_id() const noexcept { return interrupt_id_; }
  [[nodiscard]] std::uint32_t tts_bos_id() const noexcept { return tts_bos_id_; }
  [[nodiscard]] std::uint32_t tts_eos_id() const noexcept { return tts_eos_id_; }
  [[nodiscard]] std::uint32_t tts_pad_id() const noexcept { return tts_pad_id_; }
  [[nodiscard]] std::uint32_t chunk_bos_id() const noexcept { return chunk_bos_id_; }
  [[nodiscard]] std::uint32_t chunk_eos_id() const noexcept { return chunk_eos_id_; }
  [[nodiscard]] std::uint32_t chunk_tts_bos_id() const noexcept { return chunk_tts_bos_id_; }
  [[nodiscard]] std::uint32_t chunk_tts_eos_id() const noexcept { return chunk_tts_eos_id_; }
  [[nodiscard]] std::uint32_t turn_eos_id() const noexcept { return turn_eos_id_; }
  [[nodiscard]] std::uint32_t user_video_slot_open_id() const noexcept {
    return user_video_slot_open_id_;
  }
  [[nodiscard]] std::uint32_t user_video_slot_close_id() const noexcept {
    return user_video_slot_close_id_;
  }
  [[nodiscard]] std::uint32_t user_audio_slot_open_id() const noexcept {
    return user_audio_slot_open_id_;
  }
  [[nodiscard]] std::uint32_t user_audio_slot_close_id() const noexcept {
    return user_audio_slot_close_id_;
  }
  [[nodiscard]] std::uint32_t ai_spoken_slot_open_id() const noexcept {
    return ai_spoken_slot_open_id_;
  }
  [[nodiscard]] std::uint32_t ai_spoken_slot_close_id() const noexcept {
    return ai_spoken_slot_close_id_;
  }
  [[nodiscard]] std::uint32_t ai_non_spoken_slot_open_id() const noexcept {
    return ai_non_spoken_slot_open_id_;
  }
  [[nodiscard]] std::uint32_t ai_non_spoken_slot_close_id() const noexcept {
    return ai_non_spoken_slot_close_id_;
  }

  [[nodiscard]] bool is_stop_id(std::uint32_t id) const noexcept {
    return id == im_end_id_ || id == eot_id_ || (tts_eos_id_ != 0xFFFFFFFFu && id == tts_eos_id_);
  }

 private:
  void refresh_control_ids() noexcept;

  bool loaded_{false};
  BpeTokenizer bpe_{};

  std::uint32_t eot_id_{kDefaultPadId};
  std::uint32_t im_start_id_{kDefaultImStartId};
  std::uint32_t im_end_id_{kDefaultImEndId};
  std::uint32_t think_open_id_{kDefaultThinkOpenId};
  std::uint32_t think_close_id_{kDefaultThinkCloseId};
  std::uint32_t tool_call_open_id_{kDefaultToolCallOpenId};
  std::uint32_t tool_call_close_id_{kDefaultToolCallCloseId};
  std::uint32_t newline_id_{198u};
  std::uint32_t unk_id_{0u};

  std::uint32_t image_start_id_{0xFFFFFFFFu};
  std::uint32_t image_end_id_{0xFFFFFFFFu};
  std::uint32_t slice_start_id_{0xFFFFFFFFu};
  std::uint32_t slice_end_id_{0xFFFFFFFFu};

  std::uint32_t audio_placeholder_id_{0xFFFFFFFFu};
  std::uint32_t unit_start_id_{0xFFFFFFFFu};
  std::uint32_t unit_end_id_{0xFFFFFFFFu};
  std::uint32_t listen_id_{0xFFFFFFFFu};
  std::uint32_t speak_id_{0xFFFFFFFFu};
  std::uint32_t interrupt_id_{0xFFFFFFFFu};
  std::uint32_t tts_bos_id_{0xFFFFFFFFu};
  std::uint32_t tts_eos_id_{0xFFFFFFFFu};
  std::uint32_t tts_pad_id_{0xFFFFFFFFu};
  std::uint32_t chunk_bos_id_{0xFFFFFFFFu};
  std::uint32_t chunk_eos_id_{0xFFFFFFFFu};
  std::uint32_t chunk_tts_bos_id_{0xFFFFFFFFu};
  std::uint32_t chunk_tts_eos_id_{0xFFFFFFFFu};
  std::uint32_t turn_eos_id_{kDefaultImEndId};
  std::uint32_t user_video_slot_open_id_{0xFFFFFFFFu};
  std::uint32_t user_video_slot_close_id_{0xFFFFFFFFu};
  std::uint32_t user_audio_slot_open_id_{0xFFFFFFFFu};
  std::uint32_t user_audio_slot_close_id_{0xFFFFFFFFu};
  std::uint32_t ai_spoken_slot_open_id_{0xFFFFFFFFu};
  std::uint32_t ai_spoken_slot_close_id_{0xFFFFFFFFu};
  std::uint32_t ai_non_spoken_slot_open_id_{0xFFFFFFFFu};
  std::uint32_t ai_non_spoken_slot_close_id_{0xFFFFFFFFu};
};

}  // namespace glitter::minicpmo
