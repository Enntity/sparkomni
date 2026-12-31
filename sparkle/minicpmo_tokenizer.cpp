// SPDX-License-Identifier: Apache-2.0
#include "minicpmo_tokenizer.hpp"

namespace glitter::minicpmo {

bool MiniCpmoTokenizer::load(const std::string& tokenizer_json_path, std::string* err_out) {
  if (!bpe_.load(tokenizer_json_path, err_out)) {
    loaded_ = false;
    return false;
  }
  loaded_ = true;
  refresh_control_ids();
  return true;
}

std::vector<std::uint32_t> MiniCpmoTokenizer::encode(std::string_view text,
                                                     bool allow_special) const {
  if (!loaded_) return {};
  return bpe_.encode(text, allow_special);
}

std::string MiniCpmoTokenizer::decode(const std::vector<std::uint32_t>& ids,
                                      bool skip_special) const {
  if (!loaded_) return {};
  return bpe_.decode(ids, skip_special);
}

std::string MiniCpmoTokenizer::decode_token(std::uint32_t id, bool skip_special) const {
  if (!loaded_) return {};
  return bpe_.decode_token(id, skip_special);
}

bool MiniCpmoTokenizer::id_for_token(std::string_view tok, std::uint32_t& out_id) const {
  if (!loaded_) return false;
  return bpe_.id_for_token(tok, out_id);
}

void MiniCpmoTokenizer::refresh_control_ids() noexcept {
  auto lookup = [&](std::string_view s, std::uint32_t& dst) {
    std::uint32_t id = 0;
    if (bpe_.id_for_token(s, id)) dst = id;
  };
  lookup("<|endoftext|>", eot_id_);
  lookup("<|im_start|>", im_start_id_);
  lookup("<|im_end|>", im_end_id_);
  lookup("<think>", think_open_id_);
  lookup("</think>", think_close_id_);
  lookup("<tool_call>", tool_call_open_id_);
  lookup("</tool_call>", tool_call_close_id_);
  lookup("<unk>", unk_id_);

  lookup("<image>", image_start_id_);
  lookup("</image>", image_end_id_);
  lookup("<slice>", slice_start_id_);
  lookup("</slice>", slice_end_id_);

  lookup("<|audio|>", audio_placeholder_id_);
  lookup("<unit>", unit_start_id_);
  lookup("</unit>", unit_end_id_);
  lookup("<|listen|>", listen_id_);
  lookup("<|speak|>", speak_id_);
  lookup("<|interrupt|>", interrupt_id_);
  lookup("<|tts_bos|>", tts_bos_id_);
  lookup("<|tts_eos|>", tts_eos_id_);
  lookup("<|tts_pad|>", tts_pad_id_);
  lookup("<|chunk_bos|>", chunk_bos_id_);
  lookup("<|chunk_eos|>", chunk_eos_id_);
  lookup("<|chunk_tts_bos|>", chunk_tts_bos_id_);
  lookup("<|chunk_tts_eos|>", chunk_tts_eos_id_);
  turn_eos_id_ = im_end_id_;
  lookup("<|turn_eos|>", turn_eos_id_);
  lookup("<user_video_slot>", user_video_slot_open_id_);
  lookup("</user_video_slot>", user_video_slot_close_id_);
  lookup("<user_audio_slot>", user_audio_slot_open_id_);
  lookup("</user_audio_slot>", user_audio_slot_close_id_);
  lookup("<ai_spoken_slot>", ai_spoken_slot_open_id_);
  lookup("</ai_spoken_slot>", ai_spoken_slot_close_id_);
  lookup("<ai_non_spoken_slot>", ai_non_spoken_slot_open_id_);
  lookup("</ai_non_spoken_slot>", ai_non_spoken_slot_close_id_);

  const auto nl = bpe_.encode("\n", false);
  if (!nl.empty()) newline_id_ = nl[0];
}

}  // namespace glitter::minicpmo
