// SPDX-License-Identifier: Apache-2.0
#include "minicpmo_chat.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace glitter::minicpmo {
namespace {

std::string_view trim_sv(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

std::string render_msg_content(const ChatMessage& m) {
  if (m.parts.empty()) return m.content;
  std::string out;
  for (std::size_t i = 0; i < m.parts.size(); ++i) {
    if (i > 0) out.push_back('\n');
    const auto& p = m.parts[i];
    if (p.kind == ContentPart::Kind::Image) {
      out += "(<image>./</image>)";
    } else if (p.kind == ContentPart::Kind::Audio) {
      out += "<audio>./</audio>";
    } else {
      out += p.text;
    }
  }
  return out;
}

void push_seg(std::vector<EncodeSegment>& segs, std::string text, bool allow_special) {
  if (text.empty()) return;
  if (!segs.empty() && segs.back().allow_special == allow_special) {
    segs.back().text += text;
  } else {
    segs.push_back(EncodeSegment{std::move(text), allow_special});
  }
}

bool looks_like_json_literal(std::string_view v) {
  if (v.empty()) return false;
  if (v == "true" || v == "false" || v == "null") return true;
  if ((v.front() == '{' && v.back() == '}') || (v.front() == '[' && v.back() == ']')) return true;
  char* ep = nullptr;
  std::string tmp(v);
  (void)std::strtod(tmp.c_str(), &ep);
  return ep != tmp.c_str() && *ep == '\0';
}

// Extract top-level JSON object key/value pairs for exact `<parameter=k>\nv\n</parameter>` XML replay.
bool parse_top_level_json_object(std::string_view j,
                                 std::vector<std::pair<std::string, std::string>>& kvs_out) {
  kvs_out.clear();
  std::size_t p = 0;
  const std::size_t n = j.size();
  auto ws = [&]() {
    while (p < n && std::isspace(static_cast<unsigned char>(j[p]))) ++p;
  };
  auto parse_json_string = [&](std::string& out) -> bool {
    ws();
    if (p >= n || j[p] != '"') return false;
    ++p;
    out.clear();
    while (p < n) {
      char c = j[p++];
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= n) return false;
        char e = j[p++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  };
  auto skip_balanced = [&](char open_c, char close_c) -> bool {
    int depth = 0;
    bool in_str = false;
    while (p < n) {
      char c = j[p++];
      if (in_str) {
        if (c == '\\' && p < n) ++p;
        else if (c == '"') in_str = false;
      } else {
        if (c == '"') in_str = true;
        else if (c == open_c) ++depth;
        else if (c == close_c) {
          if (--depth == 0) return true;
        }
      }
    }
    return false;
  };

  ws();
  if (p >= n || j[p] != '{') return false;
  ++p;
  ws();
  if (p < n && j[p] == '}') return true;
  while (p < n) {
    std::string key;
    if (!parse_json_string(key)) return false;
    ws();
    if (p >= n || j[p] != ':') return false;
    ++p;
    ws();
    if (p >= n) return false;
    std::string val;
    if (j[p] == '"') {
      if (!parse_json_string(val)) return false;
    } else if (j[p] == '{' || j[p] == '[') {
      const std::size_t v0 = p;
      if (!skip_balanced(j[p], j[p] == '{' ? '}' : ']')) return false;
      val.assign(j.substr(v0, p - v0));
    } else {
      const std::size_t v0 = p;
      while (p < n && j[p] != ',' && j[p] != '}' && !std::isspace(static_cast<unsigned char>(j[p])))
        ++p;
      val.assign(j.substr(v0, p - v0));
    }
    kvs_out.emplace_back(std::move(key), std::move(val));
    ws();
    if (p < n && j[p] == ',') {
      ++p;
      continue;
    }
    if (p < n && j[p] == '}') return true;
    return false;
  }
  return false;
}

// Parse `<function=NAME> <parameter=K> V </parameter> ... </function>` into ToolCall.
bool parse_xml_tool_call(std::string_view body, int idx, ToolCall& out) {
  const auto fn_pos = body.find("<function=");
  if (fn_pos == std::string_view::npos) return false;
  const auto fn_gt = body.find('>', fn_pos + 10);
  if (fn_gt == std::string_view::npos) return false;
  out.name = std::string(trim_sv(body.substr(fn_pos + 10, fn_gt - (fn_pos + 10))));
  if (out.name.empty()) return false;
  out.id = "call_minicpmo_" + std::to_string(idx);

  const auto fn_end = body.find("</function>", fn_gt + 1);
  std::string_view inner = (fn_end != std::string_view::npos)
                               ? body.substr(fn_gt + 1, fn_end - (fn_gt + 1))
                               : body.substr(fn_gt + 1);

  std::ostringstream args;
  args << "{";
  bool first = true;
  std::size_t pos = 0;
  while (pos < inner.size()) {
    const auto p_pos = inner.find("<parameter=", pos);
    if (p_pos == std::string_view::npos) break;
    const auto p_gt = inner.find('>', p_pos + 11);
    if (p_gt == std::string_view::npos) break;
    const std::string_view key = trim_sv(inner.substr(p_pos + 11, p_gt - (p_pos + 11)));
    const auto p_end = inner.find("</parameter>", p_gt + 1);
    std::string_view val = (p_end != std::string_view::npos)
                               ? inner.substr(p_gt + 1, p_end - (p_gt + 1))
                               : inner.substr(p_gt + 1);
    if (!val.empty() && val.front() == '\n') val.remove_prefix(1);
    if (!val.empty() && val.back() == '\n') val.remove_suffix(1);
    if (!first) args << ",";
    first = false;
    args << "\"" << json::escape(key) << "\":";
    const std::string_view tv = trim_sv(val);
    if (looks_like_json_literal(tv)) {
      args << tv;
    } else {
      args << "\"" << json::escape(val) << "\"";
    }
    pos = (p_end != std::string_view::npos) ? (p_end + 12) : inner.size();
  }
  args << "}";
  out.arguments_json = args.str();
  return true;
}

std::size_t utf8_safe_len(std::string_view s) noexcept {
  if (s.empty()) return 0;
  std::size_t n = s.size();
  // Walk back at most 3 continuation bytes to see if the trailing lead byte is incomplete.
  std::size_t back = 0;
  while (back < 3 && back < n && (static_cast<unsigned char>(s[n - 1 - back]) & 0xC0u) == 0x80u) {
    ++back;
  }
  if (back == n) return n;
  const unsigned char lead = static_cast<unsigned char>(s[n - 1 - back]);
  std::size_t expected = 1;
  if ((lead & 0x80u) == 0) expected = 1;
  else if ((lead & 0xE0u) == 0xC0u) expected = 2;
  else if ((lead & 0xF0u) == 0xE0u) expected = 3;
  else if ((lead & 0xF8u) == 0xF0u) expected = 4;
  return (back + 1 < expected) ? (n - 1 - back) : n;
}

}  // namespace

std::vector<EncodeSegment> build_minicpmo_chat_segments(
    const std::vector<ChatMessage>& messages,
    const std::vector<std::string>& tool_schema_jsons, bool enable_thinking,
    bool add_generation_prompt, bool use_tts_template,
    std::vector<std::size_t>* ckpt_seg_indices) {
  std::vector<EncodeSegment> segs;
  if (ckpt_seg_indices) ckpt_seg_indices->clear();
  if (messages.empty()) return segs;

  const bool has_sys = (!messages.empty() &&
                        (messages[0].role == "system" || messages[0].role == "developer"));

  // 1. System + Tools header (exact match to `chat_template.jinja`)
  if (!tool_schema_jsons.empty()) {
    push_seg(segs, "<|im_start|>system\n", true);
    std::string hdr = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const auto& t : tool_schema_jsons) {
      hdr += "\n";
      hdr += t;
    }
    hdr +=
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO "
        "suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>"
        "\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the "
        "second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>"
        "\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner "
        "<function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n- You may provide optional reasoning for your "
        "function call in natural language BEFORE the function call, but NOT after\n- If there is "
        "no function call available, answer the question like normal with your current knowledge "
        "and do not tell the user about function calls\n</IMPORTANT>";
    if (has_sys) {
      const std::string sc = std::string(trim_sv(render_msg_content(messages[0])));
      if (!sc.empty()) {
        hdr += "\n\n";
        hdr += sc;
      }
    }
    push_seg(segs, std::move(hdr), false);
    push_seg(segs, "<|im_end|>\n", true);
    if (ckpt_seg_indices) ckpt_seg_indices->push_back(segs.size());
  } else if (has_sys) {
    const std::string sc = std::string(trim_sv(render_msg_content(messages[0])));
    push_seg(segs, "<|im_start|>system\n", true);
    push_seg(segs, sc, false);
    push_seg(segs, "<|im_end|>\n", true);
    if (ckpt_seg_indices) ckpt_seg_indices->push_back(segs.size());
  }

  // Locate last user query index (not a <tool_response>)
  std::size_t last_query_idx = messages.size() - 1;
  for (std::size_t rev = messages.size(); rev > 0; --rev) {
    const std::size_t i = rev - 1;
    if (messages[i].role == "user") {
      const std::string c = std::string(trim_sv(render_msg_content(messages[i])));
      const bool is_tr = (c.rfind("<tool_response>", 0) == 0 &&
                          c.size() >= 16 &&
                          c.compare(c.size() - 16, 16, "</tool_response>") == 0);
      if (!is_tr) {
        last_query_idx = i;
        break;
      }
    }
  }

  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto& m = messages[i];
    if (m.role == "system" || m.role == "developer") continue;

    // Checkpoint 1: right before the final user message for multi-turn KV prefix replay!
    if (ckpt_seg_indices && i == last_query_idx && i > (has_sys ? 1u : 0u)) {
      ckpt_seg_indices->push_back(segs.size());
    }

    const std::string raw_content = render_msg_content(m);
    const std::string content = std::string(trim_sv(raw_content));

    if (m.role == "user") {
      push_seg(segs, "<|im_start|>user\n", true);
      push_seg(segs, content, false);
      push_seg(segs, "<|im_end|>\n", true);
    } else if (m.role == "assistant") {
      std::string rc = std::string(trim_sv(m.reasoning_content));
      std::string vis = content;
      if (rc.empty()) {
        const auto cl = vis.find("</think>");
        if (cl != std::string::npos) {
          std::string_view before(vis.data(), cl);
          const auto op = before.rfind("<think>");
          if (op != std::string_view::npos) before.remove_prefix(op + 7);
          rc = std::string(trim_sv(before));
          vis = std::string(trim_sv(std::string_view(vis).substr(cl + 8)));
        }
      }
      if (i > last_query_idx && !rc.empty()) {
        push_seg(segs, "<|im_start|>assistant\n<think>\n", true);
        push_seg(segs, rc, false);
        push_seg(segs, "\n</think>\n\n", true);
        push_seg(segs, vis, false);
      } else {
        push_seg(segs, "<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
        push_seg(segs, vis, false);
      }
      if (!m.tool_calls.empty()) {
        for (std::size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
          const auto& tc = m.tool_calls[ti];
          if (ti == 0) {
            push_seg(segs, vis.empty() ? "<tool_call>\n" : "\n\n<tool_call>\n", true);
          } else {
            push_seg(segs, "\n<tool_call>\n", true);
          }
          std::string block = "<function=" + tc.name + ">\n";
          if (!tc.arguments_json.empty() && tc.arguments_json != "{}") {
            std::vector<std::pair<std::string, std::string>> kvs;
            if (parse_top_level_json_object(tc.arguments_json, kvs)) {
              for (const auto& [k, v] : kvs) {
                block += "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
              }
            } else {
              block += tc.arguments_json;
              block += "\n";
            }
          }
          block += "</function>\n";
          push_seg(segs, std::move(block), false);
          push_seg(segs, "</tool_call>", true);
        }
      }
      push_seg(segs, "<|im_end|>\n", true);
    } else if (m.role == "tool") {
      if (i == 0 || messages[i - 1].role != "tool") {
        push_seg(segs, "<|im_start|>user", true);
      }
      push_seg(segs, "\n<tool_response>\n", true);
      push_seg(segs, content, false);
      push_seg(segs, "\n</tool_response>", true);
      if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
        push_seg(segs, "<|im_end|>\n", true);
      }
    }
  }

  if (add_generation_prompt) {
    if (enable_thinking) {
      push_seg(segs, "<|im_start|>assistant\n<think>\n", true);
    } else if (use_tts_template) {
      push_seg(segs, "<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>", true);
    } else {
      push_seg(segs, "<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    }
  }
  return segs;
}

std::vector<std::uint32_t> tokenize_minicpmo_segments(
    const MiniCpmoTokenizer& tok, const std::vector<EncodeSegment>& segments,
    const std::vector<std::size_t>* ckpt_seg_indices,
    std::vector<std::uint32_t>* ckpt_tok_lens) {
  std::vector<std::uint32_t> ids;
  if (ckpt_tok_lens) ckpt_tok_lens->clear();
  for (std::size_t i = 0; i < segments.size(); ++i) {
    if (ckpt_seg_indices && ckpt_tok_lens) {
      for (std::size_t idx : *ckpt_seg_indices) {
        if (idx == i) ckpt_tok_lens->push_back(static_cast<std::uint32_t>(ids.size()));
      }
    }
    const auto chunk = tok.encode(segments[i].text, segments[i].allow_special);
    ids.insert(ids.end(), chunk.begin(), chunk.end());
  }
  if (ckpt_seg_indices && ckpt_tok_lens) {
    for (std::size_t idx : *ckpt_seg_indices) {
      if (idx == segments.size()) ckpt_tok_lens->push_back(static_cast<std::uint32_t>(ids.size()));
    }
  }
  return ids;
}

void parse_minicpmo_turn(std::string_view raw, bool prefilled_think_open,
                         std::string& thinking_out, std::string& content_out,
                         std::vector<ToolCall>& tool_calls_out) {
  thinking_out.clear();
  content_out.clear();
  tool_calls_out.clear();

  std::string_view rest = raw;
  if (prefilled_think_open) {
    const auto end_th = rest.find("</think>");
    if (end_th != std::string_view::npos) {
      thinking_out = std::string(trim_sv(rest.substr(0, end_th)));
      rest.remove_prefix(end_th + 8);
    } else {
      thinking_out = std::string(trim_sv(rest));
      return;
    }
  } else {
    const auto op = rest.find("<think>");
    const auto cl = rest.find("</think>");
    if (op != std::string_view::npos && cl != std::string_view::npos && cl > op) {
      thinking_out = std::string(trim_sv(rest.substr(op + 7, cl - (op + 7))));
      rest.remove_prefix(cl + 8);
    }
  }

  std::string vis;
  std::size_t pos = 0;
  int tc_idx = 0;
  while (pos < rest.size()) {
    const auto tc_op = rest.find("<tool_call>", pos);
    if (tc_op == std::string_view::npos) {
      vis.append(rest.substr(pos));
      break;
    }
    vis.append(rest.substr(pos, tc_op - pos));
    const auto tc_cl = rest.find("</tool_call>", tc_op + 11);
    const std::string_view body = (tc_cl != std::string_view::npos)
                                      ? rest.substr(tc_op + 11, tc_cl - (tc_op + 11))
                                      : rest.substr(tc_op + 11);
    ToolCall tc;
    if (parse_xml_tool_call(body, tc_idx, tc)) {
      tool_calls_out.push_back(std::move(tc));
      ++tc_idx;
    }
    pos = (tc_cl != std::string_view::npos) ? (tc_cl + 12) : rest.size();
  }
  content_out = std::string(trim_sv(vis));
}

MiniCpmoToolChoiceState::MiniCpmoToolChoiceState(inkling::ToolChoiceMode mode,
                                                 std::string_view forced_tool_name,
                                                 const MiniCpmoTokenizer& tok,
                                                 bool start_in_thinking, bool skip_thinking)
    : mode_(mode),
      think_close_id_(tok.think_close_id()),
      tool_open_id_(tok.tool_call_open_id()),
      im_end_id_(tok.im_end_id()),
      eot_id_(tok.eot_id()) {
  if (mode_ == inkling::ToolChoiceMode::Named && !forced_tool_name.empty()) {
    std::string prefix = "<tool_call>\n<function=";
    prefix.append(forced_tool_name);
    prefix += ">\n";
    force_seq_ = tok.encode(prefix, true);
  } else if (mode_ == inkling::ToolChoiceMode::Required) {
    force_seq_ = tok.encode("<tool_call>\n<function=", true);
  }
  if (start_in_thinking && !skip_thinking) {
    state_ = State::InThinking;
  } else if (mode_ == inkling::ToolChoiceMode::Named ||
             mode_ == inkling::ToolChoiceMode::Required) {
    state_ = State::PendingForce;
  } else {
    state_ = State::Done;
  }
}

void MiniCpmoToolChoiceState::on_thinking_closed() noexcept {
  if (state_ == State::InThinking) {
    state_ = (mode_ == inkling::ToolChoiceMode::Named ||
              mode_ == inkling::ToolChoiceMode::Required)
                 ? State::PendingForce
                 : State::Done;
  }
}

std::uint32_t MiniCpmoToolChoiceState::start_forcing() noexcept {
  if (force_seq_.empty()) {
    state_ = State::Done;
    return 0xFFFFFFFFu;
  }
  state_ = State::Forcing;
  force_pos_ = 1;
  saw_tool_invoke_ = true;
  return force_seq_[0];
}

bool MiniCpmoToolChoiceState::next_forced_token(std::uint32_t& out_id) noexcept {
  if (state_ == State::PendingForce) {
    const std::uint32_t first = start_forcing();
    if (first != 0xFFFFFFFFu) {
      out_id = first;
      return true;
    }
    return false;
  }
  if (state_ == State::Forcing) {
    if (force_pos_ < force_seq_.size()) {
      out_id = force_seq_[force_pos_++];
      if (force_pos_ >= force_seq_.size()) state_ = State::Done;
      return true;
    }
    state_ = State::Done;
  }
  return false;
}

void MiniCpmoToolChoiceState::filter_candidates(
    std::vector<std::pair<float, std::uint32_t>>& topk, bool in_thinking) const {
  if (mode_ == inkling::ToolChoiceMode::None && !in_thinking) {
    topk.erase(std::remove_if(topk.begin(), topk.end(),
                              [this](const auto& kv) { return kv.second == tool_open_id_; }),
               topk.end());
  }
}

std::uint32_t MiniCpmoToolChoiceState::step_suppress_token(bool in_thinking) const noexcept {
  if (mode_ == inkling::ToolChoiceMode::None && !in_thinking) return tool_open_id_;
  return 0xFFFFFFFFu;
}

std::uint32_t MiniCpmoToolChoiceState::intercept_sampled_token(std::uint32_t sampled_id,
                                                               bool in_thinking_before) noexcept {
  if (in_thinking_before && sampled_id == think_close_id_) {
    on_thinking_closed();
    return sampled_id;
  }
  if (!in_thinking_before && sampled_id == tool_open_id_) {
    saw_tool_invoke_ = true;
  }
  if ((mode_ == inkling::ToolChoiceMode::Required || mode_ == inkling::ToolChoiceMode::Named) &&
      !saw_tool_invoke_ && (sampled_id == im_end_id_ || sampled_id == eot_id_)) {
    const std::uint32_t f = start_forcing();
    if (f != 0xFFFFFFFFu) return f;
  }
  return sampled_id;
}

MiniCpmoSseStreamer::MiniCpmoSseStreamer(StreamSink sink, std::string model_id,
                                         bool start_in_thinking)
    : sink_(sink), model_id_(std::move(model_id)), in_thinking_(start_in_thinking) {}

bool MiniCpmoSseStreamer::emit_sse(const std::string& data_json) {
  if (!sink_.emit) return true;
  return sink_.emit(sink_.user, data_json.data(), data_json.size());
}

bool MiniCpmoSseStreamer::emit_delta(const char* field, std::string_view text) {
  if (text.empty()) return true;
  std::ostringstream oss;
  oss << "{\"id\":\"chatcmpl-glitter-minicpmo\",\"object\":\"chat.completion.chunk\","
      << "\"model\":\"" << json::escape(model_id_) << "\",\"choices\":[{\"index\":0,\"delta\":{";
  if (!sent_role_) {
    oss << "\"role\":\"assistant\",";
    sent_role_ = true;
  }
  oss << "\"" << field << "\":\"" << json::escape(text) << "\"},\"finish_reason\":null}]}";
  return emit_sse(oss.str());
}

bool MiniCpmoSseStreamer::flush_utf8(const char* field, std::string_view piece) {
  utf8_carry_.append(piece);
  const std::size_t safe = utf8_safe_len(utf8_carry_);
  if (safe == 0) return true;
  const bool ok = emit_delta(field, std::string_view(utf8_carry_.data(), safe));
  utf8_carry_.erase(0, safe);
  return ok;
}

bool MiniCpmoSseStreamer::flush_tool_xml() {
  ToolCall tc;
  if (!parse_xml_tool_call(tool_buf_, tool_idx_ + 1, tc)) {
    tool_buf_.clear();
    return true;
  }
  ++tool_idx_;
  std::ostringstream oss;
  oss << "{\"id\":\"chatcmpl-glitter-minicpmo\",\"object\":\"chat.completion.chunk\","
      << "\"model\":\"" << json::escape(model_id_) << "\",\"choices\":[{\"index\":0,\"delta\":{";
  if (!sent_role_) {
    oss << "\"role\":\"assistant\",";
    sent_role_ = true;
  }
  oss << "\"tool_calls\":[{\"index\":" << tool_idx_ << ",\"id\":\"" << json::escape(tc.id)
      << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json::escape(tc.name)
      << "\",\"arguments\":\"" << json::escape(tc.arguments_json) << "\"}}]"
      << "},\"finish_reason\":null}]}";
  tool_buf_.clear();
  return emit_sse(oss.str());
}

bool MiniCpmoSseStreamer::on_token(std::uint32_t tok_id, std::string_view piece,
                                   const MiniCpmoTokenizer& tok) {
  if (!sink_.emit) return true;
  if (tok_id == tok.think_open_id()) {
    in_thinking_ = true;
    return true;
  }
  if (tok_id == tok.think_close_id()) {
    if (!utf8_carry_.empty()) {
      (void)emit_delta("reasoning_content", utf8_carry_);
      utf8_carry_.clear();
    }
    in_thinking_ = false;
    return true;
  }
  if (tok_id == tok.tool_call_open_id()) {
    if (!utf8_carry_.empty()) {
      (void)emit_delta(in_thinking_ ? "reasoning_content" : "content", utf8_carry_);
      utf8_carry_.clear();
    }
    in_tool_call_ = true;
    tool_buf_.clear();
    return true;
  }
  if (tok_id == tok.tool_call_close_id()) {
    in_tool_call_ = false;
    return flush_tool_xml();
  }
  if (tok.is_stop_id(tok_id)) return true;
  if (in_tool_call_) {
    tool_buf_.append(piece);
    return true;
  }
  return flush_utf8(in_thinking_ ? "reasoning_content" : "content", piece);
}

bool MiniCpmoSseStreamer::emit_finish(std::string_view finish_reason, std::uint32_t prompt_tokens,
                                      std::uint32_t completion_tokens, std::uint32_t cached_tokens,
                                      std::string_view timing_json) {
  if (!sink_.emit) return true;
  if (!utf8_carry_.empty()) {
    (void)emit_delta(in_thinking_ ? "reasoning_content" : "content", utf8_carry_);
    utf8_carry_.clear();
  }
  if (in_tool_call_ && !tool_buf_.empty()) {
    in_tool_call_ = false;
    (void)flush_tool_xml();
  }
  std::ostringstream oss;
  oss << "{\"id\":\"chatcmpl-glitter-minicpmo\",\"object\":\"chat.completion.chunk\","
      << "\"model\":\"" << json::escape(model_id_) << "\",\"choices\":[{\"index\":0,\"delta\":{},"
      << "\"finish_reason\":\"" << json::escape(finish_reason) << "\"}],"
      << "\"usage\":{\"prompt_tokens\":" << prompt_tokens
      << ",\"completion_tokens\":" << completion_tokens
      << ",\"total_tokens\":" << (prompt_tokens + completion_tokens)
      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cached_tokens << "}}";
  if (!timing_json.empty()) oss << ",\"timing\":" << timing_json;
  oss << "}";
  return emit_sse(oss.str());
}

bool MiniCpmoSseStreamer::emit_interrupted() {
  if (!sink_.emit) return true;
  std::ostringstream oss;
  oss << "{\"id\":\"chatcmpl-glitter-minicpmo\",\"object\":\"chat.completion.chunk\","
      << "\"model\":\"" << json::escape(model_id_)
      << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"interrupted\"}]}";
  return emit_sse(oss.str());
}

}  // namespace glitter::minicpmo
