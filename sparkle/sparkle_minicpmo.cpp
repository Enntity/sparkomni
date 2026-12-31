// SPDX-License-Identifier: Apache-2.0
#include "minicpmo.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {
namespace {

struct JVal {
  enum Kind { Null, Bool, Number, String, Array, Object } kind{Null};
  bool bval{false};
  double nval{0.0};
  std::string sval;
  std::vector<JVal> arr;
  std::vector<std::pair<std::string, JVal>> obj;
  std::string raw_slice;

  const JVal* get(std::string_view key) const {
    if (kind != Object) return nullptr;
    for (const auto& [k, v] : obj) {
      if (k == key) return &v;
    }
    return nullptr;
  }
};

struct JParser {
  const char* p;
  const char* end;

  void ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }

  bool parse_str(std::string& out) {
    ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
        char e = *p++;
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
  }

  bool parse(JVal& v, int depth = 0) {
    if (depth > 64) return false;
    ws();
    if (p >= end) return false;
    const char* s0 = p;
    bool ok = false;
    if (*p == '"') {
      v.kind = JVal::String;
      ok = parse_str(v.sval);
    } else if (*p == '{') {
      ++p;
      v.kind = JVal::Object;
      ws();
      if (p < end && *p == '}') {
        ++p;
        ok = true;
      } else {
        while (p < end) {
          std::string k;
          if (!parse_str(k)) return false;
          ws();
          if (p >= end || *p != ':') return false;
          ++p;
          JVal child;
          if (!parse(child, depth + 1)) return false;
          v.obj.emplace_back(std::move(k), std::move(child));
          ws();
          if (p < end && *p == ',') {
            ++p;
            continue;
          }
          if (p < end && *p == '}') {
            ++p;
            ok = true;
            break;
          }
          return false;
        }
      }
    } else if (*p == '[') {
      ++p;
      v.kind = JVal::Array;
      ws();
      if (p < end && *p == ']') {
        ++p;
        ok = true;
      } else {
        while (p < end) {
          JVal child;
          if (!parse(child, depth + 1)) return false;
          v.arr.push_back(std::move(child));
          ws();
          if (p < end && *p == ',') {
            ++p;
            continue;
          }
          if (p < end && *p == ']') {
            ++p;
            ok = true;
            break;
          }
          return false;
        }
      }
    } else if (p + 4 <= end && std::string_view(p, 4) == "true") {
      p += 4;
      v.kind = JVal::Bool;
      v.bval = true;
      ok = true;
    } else if (p + 5 <= end && std::string_view(p, 5) == "false") {
      p += 5;
      v.kind = JVal::Bool;
      v.bval = false;
      ok = true;
    } else if (p + 4 <= end && std::string_view(p, 4) == "null") {
      p += 4;
      v.kind = JVal::Null;
      ok = true;
    } else {
      char* ep = nullptr;
      v.nval = std::strtod(p, &ep);
      if (ep != p) {
        p = ep;
        v.kind = JVal::Number;
        ok = true;
      }
    }
    if (ok) v.raw_slice.assign(s0, static_cast<std::size_t>(p - s0));
    return ok;
  }
};

class MiniCpmoModelSlot final : public ModelSlot {
 public:
  MiniCpmoModelSlot(ModelId id, std::string name) : id_(id), name_(std::move(name)) {}

  ModelId id() const noexcept override { return id_; }
  std::string_view name() const noexcept override { return name_; }
  ModelKind kind() const noexcept override { return ModelKind::Llm; }

  QuantumWork peek_work(std::int64_t /*now_us*/) const noexcept override { return QuantumWork{}; }
  QuantumOutcome execute_quantum(ExecContext& /*ctx*/, const QuantumWork& /*work*/) override {
    return QuantumOutcome{};
  }
  std::size_t resident_weight_bytes() const noexcept override { return engine_.weight_bytes(); }

  bool load_pack(const SparklePack& pack, SparkleRuntime& rt, std::string* err_out) override {
    if (!rt.weights) {
      if (err_out) *err_out = "MiniCPM-o load_pack requires shared WeightArena";
      return false;
    }
    cuda_ref_ = rt.cuda;
    gpu_yield_ = rt.gpu_yield;

    const std::string tok_path = pack.asset("tokenizer");
    const std::string dspark_path = pack.asset("dspark");
    const auto max_ctx = static_cast<std::uint32_t>(pack.option_int("max_ctx", 262144));
    const auto bg_max_ctx = static_cast<std::uint32_t>(pack.option_int("bg_max_ctx", 32768));
    const auto aux_max_ctx = static_cast<std::uint32_t>(pack.option_int("aux_max_ctx", 32768));
    const auto slot_max_ctx = static_cast<std::uint32_t>(pack.option_int("slot_max_ctx", 32768));
    const auto max_concurrent = static_cast<std::uint32_t>(pack.option_int("max_concurrent", 8));
    const auto chunk = static_cast<std::uint32_t>(pack.option_int("prefill_chunk", 16384));

    WeightOwnerScope own(*rt.weights, id_);
    return engine_.load(pack.weights_path, tok_path, *rt.weights, max_ctx, chunk, err_out,
                        dspark_path, bg_max_ctx, aux_max_ctx, active_stream(), max_concurrent,
                        slot_max_ctx);
  }

  void unload(SparkleRuntime& rt) noexcept override {
    engine_.unload();
    if (rt.weights) rt.weights->free_owner(id_);
    cuda_ref_ = nullptr;
    gpu_yield_ = nullptr;
  }

  bool command(std::string_view cmd, std::string_view json_args, std::string* json_out,
               std::vector<std::byte>* bin_out, std::string* err_out) override {
    if (cmd == "status" || cmd == "info") {
      if (json_out) {
        std::ostringstream oss;
        oss << "{\"arch\":\"minicpmo\",\"model\":\"minicpm-o-5.5\","
            << "\"num_layers\":" << engine_.config().num_hidden_layers
            << ",\"max_ctx\":" << engine_.config().max_ctx
            << ",\"kv_banks\":" << engine_.kv_bank_count()
            << ",\"prefill_chunk\":" << engine_.config().prefill_chunk
            << ",\"weight_bytes\":" << engine_.weight_bytes()
            << ",\"kv_bytes\":" << engine_.kv_bytes()
            << ",\"scratch_bytes\":" << engine_.scratch_bytes()
            << ",\"dspark_loaded\":" << (engine_.dspark_loaded() ? "true" : "false")
            << ",\"dspark_bytes\":" << engine_.dspark_bytes()
            << ",\"audio_loaded\":" << (engine_.audio_loaded() ? "true" : "false")
            << ",\"vision_loaded\":" << (engine_.vision_loaded() ? "true" : "false")
            << ",\"tts_loaded\":" << (engine_.tts_loaded() ? "true" : "false")
            << ",\"fp8_lm_head\":" << (engine_.fp8_lm_head() ? "true" : "false")
            << ",\"cuda_graphs\":" << (engine_.cuda_graphs_enabled() ? "true" : "false") << "}";
        *json_out = oss.str();
      }
      return true;
    }
    if (cmd == "barge_in") {
      engine_.duplex_barge_in();
      if (json_out) *json_out = "{\"ok\":true,\"barge_in\":true}";
      return true;
    }
    if (cmd == "reset" || cmd == "duplex_reset" || cmd == "duplex_prepare" ||
        cmd == "duplex_step" || cmd == "encode_audio" || cmd == "encode_vision" ||
        cmd == "tts_generate_codes" || cmd == "chat" || cmd == "generate" || cmd == "warm" ||
        cmd == "systemone") {
      if (in_flight_.exchange(true, std::memory_order_acq_rel)) {
        if (err_out) *err_out = "MiniCPM-o concurrent re-entry rejected";
        return false;
      }
      struct ClearBusy {
        std::atomic<bool>& flag;
        ~ClearBusy() { flag.store(false, std::memory_order_release); }
      } guard{in_flight_};

      if (cmd == "reset" || cmd == "duplex_reset") {
        if (cmd == "duplex_reset") engine_.duplex_reset(active_stream());
        else engine_.reset_cache(active_stream());
        if (json_out) *json_out = "{\"ok\":true}";
        return true;
      }
      if (cmd == "duplex_prepare") {
        return exec_duplex_prepare(json_args, json_out, err_out);
      }
      if (cmd == "duplex_step") {
        return exec_duplex_step(json_args, json_out, err_out);
      }
      if (cmd == "encode_audio") {
        return exec_encode_audio(json_args, json_out, bin_out, err_out);
      }
      if (cmd == "encode_vision") {
        return exec_encode_vision(json_args, json_out, bin_out, err_out);
      }
      if (cmd == "tts_generate_codes") {
        return exec_tts_generate_codes(json_args, json_out, err_out);
      }
      std::string resp;
      if (!exec_chat(cmd == "generate", cmd == "warm", cmd == "systemone", json_args, resp,
                     err_out))
        return false;
      if (json_out) *json_out = std::move(resp);
      return true;
    }
    if (err_out) *err_out = "Unknown MiniCPM-o command: " + std::string(cmd);
    return false;
  }

 private:
  void* active_stream() const noexcept {
#if GLITTER_HAS_CUDA
    return cuda_ref_ ? static_cast<void*>(cuda_ref_->stream()) : nullptr;
#else
    return nullptr;
#endif
  }

  bool exec_duplex_prepare(std::string_view payload, std::string* json_out, std::string* err_out) {
    JVal root;
    if (!payload.empty()) {
      JParser jp{payload.data(), payload.data() + payload.size()};
      if (!jp.parse(root) || root.kind != JVal::Object) {
        if (err_out) *err_out = "duplex_prepare: invalid JSON";
        return false;
      }
    }
    std::string sys;
    if (const auto* s = root.get("system_prompt"); s && s->kind == JVal::String) sys = s->sval;
    std::uint32_t flc = 0u;
    if (const auto* f = root.get("force_listen_count"); f && f->kind == JVal::Number)
      flc = static_cast<std::uint32_t>(std::max(0.0, f->nval));
    if (!engine_.duplex_prepare(sys, flc, active_stream(), err_out)) return false;
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  bool exec_duplex_step(std::string_view payload, std::string* json_out, std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "duplex_step: invalid JSON";
      return false;
    }
    std::vector<float> pcm;
    if (const auto* a = root.get("audio"); a && a->kind == JVal::String && !a->sval.empty()) {
      if (!minicpmo::decode_audio_uri_or_path(a->sval, pcm, err_out)) return false;
    }
    std::vector<std::uint8_t> rgb;
    std::uint32_t fw = 0u, fh = 0u;
    if (const auto* im = root.get("image"); im && im->kind == JVal::String && !im->sval.empty()) {
      if (!minicpmo::decode_image_uri_or_path(im->sval, fw, fh, rgb, err_out)) return false;
    }
    std::uint32_t max_spk = 32u;
    if (const auto* v = root.get("max_speak_tokens"); v && v->kind == JVal::Number)
      max_spk = static_cast<std::uint32_t>(std::max(1.0, v->nval));
    float thresh = 0.5f;
    if (const auto* v = root.get("speak_threshold"); v && v->kind == JVal::Number)
      thresh = static_cast<float>(v->nval);
    float lscale = 1.0f;
    if (const auto* v = root.get("listen_prob_scale"); v && v->kind == JVal::Number)
      lscale = static_cast<float>(v->nval);
    bool gen_tts = true;
    if (const auto* v = root.get("generate_tts_codes"); v && v->kind == JVal::Bool)
      gen_tts = v->bval;

    minicpmo::DuplexUnitResult dr;
    if (!engine_.duplex_step(pcm.empty() ? nullptr : pcm.data(), pcm.size(),
                             rgb.empty() ? nullptr : rgb.data(), fw, fh, max_spk, thresh, gen_tts,
                             dr, active_stream(), err_out, lscale))
      return false;
    if (json_out) {
      std::ostringstream oss;
      oss << std::setprecision(6) << "{\"unit_index\":" << dr.unit_index
          << ",\"is_listen\":" << (dr.is_listen ? "true" : "false")
          << ",\"end_of_turn\":" << (dr.end_of_turn ? "true" : "false")
          << ",\"p_speak\":" << dr.p_speak << ",\"text\":\"" << json::escape(dr.text)
          << "\",\"text_tokens\":[";
      for (std::size_t i = 0; i < dr.text_tokens.size(); ++i) {
        if (i) oss << ",";
        oss << dr.text_tokens[i];
      }
      oss << "],\"audio_codes\":[";
      for (std::size_t i = 0; i < dr.audio_codes.size(); ++i) {
        if (i) oss << ",";
        oss << dr.audio_codes[i];
      }
      oss << "],\"timing\":{\"vision_ms\":" << dr.vision_ms << ",\"audio_ms\":" << dr.audio_ms
          << ",\"prefill_ms\":" << dr.prefill_ms << ",\"decode_ms\":" << dr.decode_ms
          << ",\"tts_ms\":" << dr.tts_ms << "}}";
      *json_out = oss.str();
    }
    return true;
  }

  bool exec_encode_audio(std::string_view payload, std::string* json_out,
                         std::vector<std::byte>* bin_out, std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "encode_audio: invalid JSON";
      return false;
    }
    const auto* a = root.get("audio");
    if (!a || a->kind != JVal::String || a->sval.empty()) {
      if (err_out) *err_out = "encode_audio: missing 'audio'";
      return false;
    }
    bool streaming = false;
    if (const auto* st = root.get("streaming"); st && st->kind == JVal::Bool) streaming = st->bval;
    std::vector<float> pcm;
    if (!minicpmo::decode_audio_uri_or_path(a->sval, pcm, err_out)) return false;

    const auto t0 = std::chrono::steady_clock::now();
    const void* d_out = nullptr;
    std::uint32_t n_tok = 0u;
    if (!engine_.audio_encoder().encode_pcm_16k(pcm.data(), pcm.size(), streaming, d_out, n_tok,
                                                active_stream(), err_out))
      return false;
#if GLITTER_HAS_CUDA
    if (bin_out && d_out && n_tok > 0u) {
      const std::size_t nb =
          static_cast<std::size_t>(n_tok) * minicpmo::WhisperAudioEncoder::kOutDim * 2u;
      bin_out->resize(nb);
      auto s = static_cast<cudaStream_t>(active_stream());
      cudaMemcpyAsync(bin_out->data(), d_out, nb, cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
    } else {
      cudaStreamSynchronize(static_cast<cudaStream_t>(active_stream()));
    }
#else
    (void)bin_out;
#endif
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (json_out) {
      std::ostringstream oss;
      oss << std::setprecision(6) << "{\"tokens\":" << n_tok
          << ",\"dim\":" << minicpmo::WhisperAudioEncoder::kOutDim
          << ",\"samples_16k\":" << pcm.size() << ",\"ms\":" << ms << "}";
      *json_out = oss.str();
    }
    return true;
  }

  bool exec_encode_vision(std::string_view payload, std::string* json_out,
                          std::vector<std::byte>* bin_out, std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "encode_vision: invalid JSON";
      return false;
    }
    const auto* im = root.get("image");
    if (!im || im->kind != JVal::String || im->sval.empty()) {
      if (err_out) *err_out = "encode_vision: missing 'image'";
      return false;
    }
    std::uint32_t max_slices = 9u;
    if (const auto* ms_v = root.get("max_slice_nums"); ms_v && ms_v->kind == JVal::Number)
      max_slices = static_cast<std::uint32_t>(std::max(0.0, ms_v->nval));
    std::vector<std::uint8_t> rgb;
    std::uint32_t w = 0u, h = 0u;
    if (!minicpmo::decode_image_uri_or_path(im->sval, w, h, rgb, err_out)) return false;

    const auto t0 = std::chrono::steady_clock::now();
    const void* d_out = nullptr;
    std::uint32_t total_toks = 0u;
    minicpmo::CanvasImageSpec spec;
    if (!engine_.vision_encoder().encode_rgb_hd(rgb.data(), w, h, max_slices, d_out, total_toks,
                                                spec, active_stream(), err_out))
      return false;
#if GLITTER_HAS_CUDA
    if (bin_out && d_out && total_toks > 0u) {
      const std::size_t nb =
          static_cast<std::size_t>(total_toks) * minicpmo::MiniCpmVisionEncoder::kOutDim * 2u;
      bin_out->resize(nb);
      auto s = static_cast<cudaStream_t>(active_stream());
      cudaMemcpyAsync(bin_out->data(), d_out, nb, cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
    } else {
      cudaStreamSynchronize(static_cast<cudaStream_t>(active_stream()));
    }
#else
    (void)bin_out;
#endif
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (json_out) {
      std::ostringstream oss;
      oss << std::setprecision(6) << "{\"tokens\":" << total_toks
          << ",\"dim\":" << minicpmo::MiniCpmVisionEncoder::kOutDim
          << ",\"thumb_h\":" << spec.thumb_h << ",\"thumb_w\":" << spec.thumb_w
          << ",\"rows\":" << spec.rows << ",\"cols\":" << spec.cols
          << ",\"slice_h\":" << spec.slice_h << ",\"slice_w\":" << spec.slice_w
          << ",\"ms\":" << ms << "}";
      *json_out = oss.str();
    }
    return true;
  }

  bool exec_tts_generate_codes(std::string_view payload, std::string* json_out,
                               std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "tts_generate_codes: invalid JSON";
      return false;
    }
    std::vector<std::uint32_t> tids;
    if (const auto* arr = root.get("text_tokens"); arr && arr->kind == JVal::Array) {
      for (const auto& x : arr->arr) {
        if (x.kind == JVal::Number) tids.push_back(static_cast<std::uint32_t>(std::max(0.0, x.nval)));
      }
    } else if (const auto* txt = root.get("text"); txt && txt->kind == JVal::String) {
      tids = engine_.tokenizer().encode(txt->sval, false);
    }
    if (tids.empty()) {
      if (err_out) *err_out = "tts_generate_codes: missing 'text' or 'text_tokens'";
      return false;
    }
    std::uint32_t max_aud = 250u;
    if (const auto* v = root.get("max_audio_tokens"); v && v->kind == JVal::Number)
      max_aud = static_cast<std::uint32_t>(std::max(1.0, v->nval));
    float temp = 0.8f;
    if (const auto* v = root.get("temperature"); v && v->kind == JVal::Number)
      temp = static_cast<float>(v->nval);
    if (const auto* r = root.get("reset"); r && r->kind == JVal::Bool && r->bval) {
      engine_.tts_head().reset();
    }

    const void* d_spk = nullptr;
    std::uint32_t n_spk = 0u;
    if (const auto* sa = root.get("speaker_audio");
        sa && sa->kind == JVal::String && !sa->sval.empty() && engine_.audio_loaded()) {
      std::vector<float> spk_pcm;
      if (!minicpmo::decode_audio_uri_or_path(sa->sval, spk_pcm, err_out)) return false;
      if (!engine_.audio_encoder().encode_pcm_16k(spk_pcm.data(), spk_pcm.size(), false, d_spk,
                                                  n_spk, active_stream(), err_out))
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::uint32_t> codes;
    if (!engine_.tts_head().generate_codes(tids, nullptr, max_aud, temp, codes, active_stream(),
                                           err_out, d_spk, n_spk))
      return false;
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (json_out) {
      std::ostringstream oss;
      oss << std::setprecision(6) << "{\"audio_codes\":[";
      for (std::size_t i = 0; i < codes.size(); ++i) {
        if (i) oss << ",";
        oss << codes[i];
      }
      oss << "],\"count\":" << codes.size() << ",\"ms\":" << ms << "}";
      *json_out = oss.str();
    }
    return true;
  }

  bool exec_chat(bool raw_prompt, bool warm_only, bool is_systemone, std::string_view payload,
                 std::string& resp, std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "minicpmo: invalid JSON payload";
      return false;
    }

    minicpmo::GenerateParams params;
    if (is_systemone) params.kv_bank = 2;
    if (warm_only) {
      params.max_tokens = 0u;
    } else if (const auto* v = root.get("max_tokens"); v && v->kind == JVal::Number) {
      params.max_tokens = static_cast<std::uint32_t>(std::max(0.0, v->nval));
    } else if (const auto* v2 = root.get("max_completion_tokens");
               v2 && v2->kind == JVal::Number) {
      params.max_tokens = static_cast<std::uint32_t>(std::max(0.0, v2->nval));
    }
    if (const auto* v = root.get("temperature"); v && v->kind == JVal::Number) {
      params.temperature = static_cast<float>(v->nval);
    }
    if (const auto* v = root.get("top_p"); v && v->kind == JVal::Number) {
      params.top_p = static_cast<float>(v->nval);
    }
    if (const auto* v = root.get("top_k"); v && v->kind == JVal::Number) {
      params.top_k = static_cast<std::uint32_t>(std::max(0.0, v->nval));
    }
    if (const auto* v = root.get("presence_penalty"); v && v->kind == JVal::Number) {
      params.presence_penalty = static_cast<float>(std::clamp(v->nval, -2.0, 2.0));
    }
    if (const auto* v = root.get("frequency_penalty"); v && v->kind == JVal::Number) {
      params.frequency_penalty = static_cast<float>(std::clamp(v->nval, -2.0, 2.0));
    }
    if (const auto* v = root.get("repetition_penalty"); v && v->kind == JVal::Number) {
      params.repetition_penalty = static_cast<float>(std::clamp(v->nval, 0.5, 4.0));
    }
    if (const auto* v = root.get("seed"); v && v->kind == JVal::Number) {
      params.seed = static_cast<std::uint64_t>(std::max(0.0, v->nval));
    }
    if (const auto* v = root.get("enable_thinking"); v && v->kind == JVal::Bool) {
      params.enable_thinking = v->bval;
    } else if (const auto* kw = root.get("chat_template_kwargs"); kw && kw->kind == JVal::Object) {
      if (const auto* et = kw->get("enable_thinking"); et && et->kind == JVal::Bool) {
        params.enable_thinking = et->bval;
      }
    }
    if (const auto* v = root.get("skip_thinking"); v && v->kind == JVal::Bool && v->bval) {
      params.skip_thinking = true;
    }
    if (const auto* v = root.get("dspark"); v && v->kind == JVal::Bool && !v->bval) {
      params.disable_dspark = true;
    }
    if (const auto* v = root.get("dspark_verify_rows");
        v && v->kind == JVal::Number && v->nval >= 2.0) {
      params.dspark_verify_rows = static_cast<std::uint32_t>(v->nval);
    }

    std::vector<std::string> declared_tools;
    if (const auto* v = root.get("tools"); v && v->kind == JVal::Array) {
      for (const auto& t : v->arr) {
        if (t.kind != JVal::Object) continue;
        const JVal* fn = t.get("function");
        if (!fn || fn->kind != JVal::Object) fn = &t;
        const JVal* nm = fn->get("name");
        if (!nm || nm->kind != JVal::String || nm->sval.empty()) continue;
        declared_tools.push_back(nm->sval);
        if (!t.raw_slice.empty()) params.tool_schema_jsons.push_back(t.raw_slice);
      }
    }
    if (const auto* tc = root.get("tool_choice")) {
      if (tc->kind == JVal::String) {
        if (tc->sval == "none") params.tool_choice_mode = inkling::ToolChoiceMode::None;
        else if (tc->sval == "required") {
          params.tool_choice_mode =
              (declared_tools.size() == 1) ? inkling::ToolChoiceMode::Named
                                           : inkling::ToolChoiceMode::Required;
          if (declared_tools.size() == 1) params.forced_tool_name = declared_tools[0];
        }
      } else if (tc->kind == JVal::Object) {
        const JVal* fn = tc->get("function");
        const JVal* nm = (fn && fn->kind == JVal::Object) ? fn->get("name") : tc->get("name");
        if (nm && nm->kind == JVal::String && !nm->sval.empty()) {
          params.tool_choice_mode = inkling::ToolChoiceMode::Named;
          params.forced_tool_name = nm->sval;
        }
      }
    }

    if (gpu_yield_) {
      params.on_quantum_yield = [h = gpu_yield_]() {
        if (h->fn) h->fn(h->user);
      };
    }
    const CancelHook cancel = current_thread_cancel_hook();
    if (!is_systemone) params.kv_bank = cancel.kv_bank;
    params.prefill_chunk_override = cancel.prefill_chunk_override;
    if (const auto* v = root.get("kv_bank"); v && v->kind == JVal::Number) {
      params.kv_bank = static_cast<int>(v->nval);
    }
    if (cancel.is_cancelled) {
      params.should_cancel = [cancel]() { return cancel.is_cancelled(cancel.user); };
    }

    const bool start_in_thinking = !raw_prompt && params.enable_thinking && !params.skip_thinking;
    const StreamSink sink = current_thread_stream_sink();
    const std::string& resp_model = name_.empty() ? std::string("sparkomni") : name_;
    minicpmo::MiniCpmoSseStreamer streamer(sink, resp_model, start_in_thinking);
    if (sink.emit) {
      params.on_token = [&streamer, this](std::uint32_t id, std::string_view piece) {
        return streamer.on_token(id, piece, engine_.tokenizer());
      };
    }

    minicpmo::GenerateResult out;
    if (raw_prompt) {
      const auto* pr = root.get("prompt");
      if (!pr || pr->kind != JVal::String) {
        if (err_out) *err_out = "minicpmo generate: missing 'prompt'";
        return false;
      }
      if (!engine_.generate_prompt(pr->sval, params, out, active_stream(), err_out)) return false;
    } else {
      std::vector<minicpmo::ChatMessage> msgs;
      if (const auto* ms = root.get("messages"); ms && ms->kind == JVal::Array) {
        for (const auto& item : ms->arr) {
          if (item.kind != JVal::Object) continue;
          minicpmo::ChatMessage cm;
          if (const auto* r = item.get("role"); r && r->kind == JVal::String) cm.role = r->sval;
          if (const auto* c = item.get("content")) {
            if (c->kind == JVal::String) {
              cm.content = c->sval;
            } else if (c->kind == JVal::Array) {
              for (const auto& part : c->arr) {
                if (part.kind == JVal::String) {
                  cm.parts.push_back(
                      minicpmo::ContentPart{minicpmo::ContentPart::Kind::Text, part.sval, {}});
                } else if (part.kind == JVal::Object) {
                  const auto* pt = part.get("type");
                  const std::string ptype = (pt && pt->kind == JVal::String) ? pt->sval : "";
                  if (ptype == "image_url" || ptype == "image") {
                    std::string murl;
                    if (const auto* iu = part.get("image_url")) {
                      if (iu->kind == JVal::String) murl = iu->sval;
                      else if (iu->kind == JVal::Object) {
                        if (const auto* u = iu->get("url"); u && u->kind == JVal::String)
                          murl = u->sval;
                      }
                    } else if (const auto* u = part.get("url"); u && u->kind == JVal::String) {
                      murl = u->sval;
                    } else if (const auto* im = part.get("image"); im && im->kind == JVal::String) {
                      murl = im->sval;
                    }
                    cm.parts.push_back(
                        minicpmo::ContentPart{minicpmo::ContentPart::Kind::Image, {}, std::move(murl)});
                  } else if (ptype == "input_audio" || ptype == "audio_url" || ptype == "audio") {
                    std::string murl;
                    if (const auto* ia = part.get("input_audio")) {
                      if (ia->kind == JVal::String) murl = ia->sval;
                      else if (ia->kind == JVal::Object) {
                        if (const auto* d = ia->get("data"); d && d->kind == JVal::String)
                          murl = d->sval;
                      }
                    } else if (const auto* au = part.get("audio_url")) {
                      if (au->kind == JVal::String) murl = au->sval;
                      else if (au->kind == JVal::Object) {
                        if (const auto* u = au->get("url"); u && u->kind == JVal::String)
                          murl = u->sval;
                      }
                    } else if (const auto* d = part.get("data"); d && d->kind == JVal::String) {
                      murl = d->sval;
                    }
                    cm.parts.push_back(
                        minicpmo::ContentPart{minicpmo::ContentPart::Kind::Audio, {}, std::move(murl)});
                  } else if (const auto* t = part.get("text"); t && t->kind == JVal::String) {
                    cm.parts.push_back(
                        minicpmo::ContentPart{minicpmo::ContentPart::Kind::Text, t->sval, {}});
                  }
                }
              }
            }
          }
          if (const auto* rc = item.get("reasoning_content"); rc && rc->kind == JVal::String) {
            cm.reasoning_content = rc->sval;
          }
          if (const auto* tcs = item.get("tool_calls"); tcs && tcs->kind == JVal::Array) {
            for (const auto& tci : tcs->arr) {
              if (tci.kind != JVal::Object) continue;
              minicpmo::ToolCall tc;
              if (const auto* id = tci.get("id"); id && id->kind == JVal::String) tc.id = id->sval;
              const JVal* fn = tci.get("function");
              if (!fn || fn->kind != JVal::Object) fn = &tci;
              if (const auto* nm = fn->get("name"); nm && nm->kind == JVal::String) tc.name = nm->sval;
              if (const auto* ar = fn->get("arguments")) {
                tc.arguments_json = (ar->kind == JVal::String) ? ar->sval : ar->raw_slice;
              }
              if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
            }
          }
          msgs.push_back(std::move(cm));
        }
      } else if (const auto* pr = root.get("prompt"); pr && pr->kind == JVal::String) {
        msgs.push_back(minicpmo::ChatMessage{"user", pr->sval, {}, {}, {}, {}, {}});
      } else {
        if (err_out) *err_out = "minicpmo chat: missing 'messages' or 'prompt'";
        return false;
      }
      if (!engine_.chat(msgs, params, out, active_stream(), err_out)) return false;
    }

    std::ostringstream timing_ss;
    timing_ss << std::setprecision(6) << "{\"prefill_ms\":" << out.prefill_ms
              << ",\"decode_ms\":" << out.decode_ms << ",\"tok_per_sec\":" << out.tok_per_sec
              << ",\"kv_bank\":" << out.kv_bank;
    if (out.vision_ms > 0.0) timing_ss << ",\"vision_ms\":" << out.vision_ms;
    if (out.audio_ms > 0.0) timing_ss << ",\"audio_ms\":" << out.audio_ms;
    if (out.spec_steps > 0u) {
      timing_ss << ",\"dspark_steps\":" << out.spec_steps
                << ",\"dspark_accepted_tokens\":" << out.spec_accepted_tokens
                << ",\"dspark_avg_accept\":" << out.spec_avg_accept
                << ",\"dspark_avg_verify_k\":" << out.spec_avg_verify_k
                << ",\"copy_steps\":" << out.copy_steps
                << ",\"dspark_propose_ms\":" << out.dspark_propose_ms
                << ",\"dspark_verify_ms\":" << out.dspark_verify_ms;
    }
    timing_ss << "}";
    const std::string timing_json = timing_ss.str();

    std::ostringstream oss;
    oss << std::setprecision(6)
        << "{\"id\":\"chatcmpl-glitter-minicpmo\",\"object\":\"chat.completion\","
        << "\"model\":\"" << json::escape(resp_model) << "\",\"choices\":[{\"index\":0,\"message\":{"
        << "\"role\":\"assistant\",\"content\":\"" << json::escape(out.content) << "\"";
    if (!out.thinking.empty()) {
      oss << ",\"reasoning_content\":\"" << json::escape(out.thinking) << "\"";
    }
    if (!out.tool_calls.empty()) {
      oss << ",\"tool_calls\":[";
      for (std::size_t i = 0; i < out.tool_calls.size(); ++i) {
        if (i) oss << ",";
        oss << "{\"id\":\"" << json::escape(out.tool_calls[i].id)
            << "\",\"type\":\"function\",\"function\":{\"name\":\""
            << json::escape(out.tool_calls[i].name) << "\",\"arguments\":\""
            << json::escape(out.tool_calls[i].arguments_json) << "\"}}";
      }
      oss << "]";
    }
    oss << "},\"finish_reason\":\"" << json::escape(out.finish_reason) << "\"}],"
        << "\"usage\":{\"prompt_tokens\":" << out.prompt_tokens
        << ",\"completion_tokens\":" << out.completion_tokens
        << ",\"total_tokens\":" << (out.prompt_tokens + out.completion_tokens)
        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << out.cached_tokens << "}},"
        << "\"timing\":" << timing_json << "}";
    resp = oss.str();

    if (sink.emit) {
      if (out.finish_reason == "interrupted") (void)streamer.emit_interrupted();
      else (void)streamer.emit_finish(out.finish_reason, out.prompt_tokens, out.completion_tokens,
                                      out.cached_tokens, timing_json);
    }
    return true;
  }

  ModelId id_;
  std::string name_;
  const CudaContext* cuda_ref_{nullptr};
  const GpuYieldHook* gpu_yield_{nullptr};
  std::atomic<bool> in_flight_{false};
  minicpmo::MiniCpmoEngine engine_;
};

bool probe_minicpmo(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "MiniCPM-o SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;

  const std::size_t max_ctx = static_cast<std::size_t>(pack.option_int("max_ctx", 262144));
  const auto bank_bytes = [](std::size_t ctx, std::size_t ckpts) -> std::size_t {
    // 10 FullAttn layers BF16 + FP8 KV (~31 KiB/tok) + 30 GDN layers * (1 + ckpts) + staging
    return ctx * 31488ull + (1ull + ckpts) * 35389440ull + 8ull * 1024ull * 1024ull;
  };
  std::size_t state_bytes = bank_bytes(max_ctx, 4);
  if (max_ctx >= 4096ull) {
    const int mc = std::clamp(pack.option_int("max_concurrent", 8), 1, 16);
    const auto slot_ctx = static_cast<std::size_t>(std::max(0, pack.option_int("slot_max_ctx", 32768)));
    const auto bg = static_cast<std::size_t>(std::max(0, pack.option_int("bg_max_ctx", 32768)));
    const auto aux = static_cast<std::size_t>(std::max(0, pack.option_int("aux_max_ctx", 32768)));
    for (int b = 1; b < mc; ++b) {
      std::size_t c = slot_ctx;
      if (b == 1 && bg > 0) c = bg;
      else if (b == 2 && aux > 0) c = aux;
      if (c == 0) break;
      state_bytes += bank_bytes(std::min(max_ctx, c), 1);
    }
  }
  // Q2-exact LM head (~200 MiB) + swizzled scales & ptr tables (~32 MiB)
  std::size_t extra = 232ull * 1024ull * 1024ull;
  if (!pack.asset("dspark").empty()) extra += 590ull * 1024ull * 1024ull;

  out->weight_bytes = gf.payload_bytes();
  out->private_state_bytes = state_bytes + extra;
  out->scratch_bytes = 960ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_minicpmo(ModelId id, const char* name) {
  return new MiniCpmoModelSlot(id, name ? name : "minicpm-o-5.5");
}

void destroy_minicpmo(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kMiniCpmoSparkleDesc{
    kSparkleAbiVersion,
    "minicpmo",
    "minicpmo55,minicpm-o-5.5,minicpm_o_5_5,minicpmo_nvfp4,minicpmo-5.5-nvfp4",
    "1.0.0",
    ModelKind::Llm,
    kSparkleCapKvPool,
    &probe_minicpmo,
    &create_minicpmo,
    &destroy_minicpmo,
};

}  // namespace
}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kMiniCpmoSparkleDesc;
}
