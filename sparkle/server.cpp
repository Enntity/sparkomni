// SPDX-License-Identifier: Apache-2.0
#include "server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/sparkle.hpp"
#include "minicpmo.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::minicpmo {
namespace {

std::atomic<bool> g_stop{false};
std::atomic<int> g_listen_fd{-1};

void handle_signal(int /*sig*/) {
  g_stop.store(true, std::memory_order_release);
  const int fd = g_listen_fd.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
}

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string_view trim_ws(std::string_view s) {
  while (!s.empty() &&
         (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() &&
         (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool const_time_eq(std::string_view a, std::string_view b) noexcept {
  const std::size_t n = std::max(a.size(), b.size());
  unsigned char diff = (a.size() != b.size()) ? 1u : 0u;
  for (std::size_t i = 0; i < n; ++i) {
    const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
    const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
    diff |= static_cast<unsigned char>(ca ^ cb);
  }
  return diff == 0u;
}

bool send_all(int fd, const char* data, std::size_t len) noexcept {
  std::size_t sent = 0;
  while (sent < len) {
#ifdef MSG_NOSIGNAL
    const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#else
    const ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

void send_http(int fd, int status, const char* reason, std::string_view content_type,
               std::string_view body, std::string_view extra_headers = {}) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << reason << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: Content-Type, Authorization, X-Session-Id\r\n"
      << "Cache-Control: no-store\r\n";
  if (!extra_headers.empty()) hdr << extra_headers;
  hdr << "Connection: close\r\n\r\n";
  const std::string hs = hdr.str();
  if (!send_all(fd, hs.data(), hs.size())) return;
  if (!body.empty()) (void)send_all(fd, body.data(), body.size());
}

void send_json_error(int fd, int status, const char* reason, std::string_view msg,
                     std::string_view extra_headers = {}) {
  const std::string body =
      std::string("{\"error\":{\"message\":\"") + json::escape(msg) + "\"}}";
  send_http(fd, status, reason, "application/json", body, extra_headers);
}

const char* http_reason_for(int status) noexcept {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 409: return "Conflict";
    case 413: return "Payload Too Large";
    case 429: return "Too Many Requests";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
  }
}

// ── Lightweight JSON AST for direct zero-hop request parsing ─────────────────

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

// ── HTTP/1.1 Parsing ─────────────────────────────────────────────────────────

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::unordered_map<std::string, std::string> headers;
  std::string body;
};

bool decode_chunked_body(std::string_view raw, std::string& out, std::size_t max_bytes) {
  out.clear();
  std::size_t p = 0;
  while (p < raw.size()) {
    const std::size_t crlf = raw.find("\r\n", p);
    if (crlf == std::string_view::npos) return false;
    std::string_view sz_sv = raw.substr(p, crlf - p);
    const std::size_t semi = sz_sv.find(';');
    if (semi != std::string_view::npos) sz_sv = sz_sv.substr(0, semi);
    sz_sv = trim_ws(sz_sv);
    std::size_t chunk_len = 0;
    for (char c : sz_sv) {
      chunk_len <<= 4;
      if (c >= '0' && c <= '9') chunk_len |= static_cast<std::size_t>(c - '0');
      else if (c >= 'a' && c <= 'f') chunk_len |= static_cast<std::size_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') chunk_len |= static_cast<std::size_t>(c - 'A' + 10);
      else return false;
    }
    p = crlf + 2;
    if (chunk_len == 0) return true;
    if (out.size() + chunk_len > max_bytes || p + chunk_len + 2 > raw.size()) return false;
    out.append(raw.substr(p, chunk_len));
    p += chunk_len + 2;
  }
  return false;
}

bool read_http_request(int fd, std::size_t max_body_bytes, HttpRequest& req, int& err_status) {
  err_status = 400;
  std::string buf;
  buf.reserve(4096);
  char tmp[16384];
  std::size_t hdr_end = std::string::npos;

  while (hdr_end == std::string::npos) {
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    buf.append(tmp, static_cast<std::size_t>(n));
    hdr_end = buf.find("\r\n\r\n");
    if (buf.size() > 65536 && hdr_end == std::string::npos) {
      err_status = 431;
      return false;
    }
  }

  const std::string_view head(buf.data(), hdr_end);
  const std::size_t line_end = head.find("\r\n");
  const std::string_view req_line =
      (line_end == std::string_view::npos) ? head : head.substr(0, line_end);
  const std::size_t sp1 = req_line.find(' ');
  const std::size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos
                                                          : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) return false;
  req.method = std::string(req_line.substr(0, sp1));
  const std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const std::size_t qpos = target.find('?');
  if (qpos == std::string_view::npos) {
    req.path = std::string(target);
  } else {
    req.path = std::string(target.substr(0, qpos));
    req.query = std::string(target.substr(qpos + 1));
  }

  std::size_t pos = (line_end == std::string_view::npos) ? head.size() : line_end + 2;
  while (pos < head.size()) {
    const std::size_t nxt = head.find("\r\n", pos);
    const std::string_view line =
        (nxt == std::string_view::npos) ? head.substr(pos) : head.substr(pos, nxt - pos);
    const std::size_t col = line.find(':');
    if (col != std::string_view::npos) {
      req.headers[to_lower_ascii(trim_ws(line.substr(0, col)))] =
          std::string(trim_ws(line.substr(col + 1)));
    }
    if (nxt == std::string_view::npos) break;
    pos = nxt + 2;
  }

  if (auto it = req.headers.find("expect");
      it != req.headers.end() && to_lower_ascii(it->second) == "100-continue") {
    constexpr const char* kCont = "HTTP/1.1 100 Continue\r\n\r\n";
    (void)send_all(fd, kCont, std::strlen(kCont));
  }

  std::string body_raw = buf.substr(hdr_end + 4);
  const bool is_chunked =
      (req.headers.count("transfer-encoding") &&
       to_lower_ascii(req.headers["transfer-encoding"]).find("chunked") != std::string::npos);

  if (is_chunked) {
    while (body_raw.find("0\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
      }
      body_raw.append(tmp, static_cast<std::size_t>(n));
      if (body_raw.size() > max_body_bytes + 65536) {
        err_status = 413;
        return false;
      }
    }
    if (!decode_chunked_body(body_raw, req.body, max_body_bytes)) return false;
  } else if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
    const std::size_t clen = static_cast<std::size_t>(std::strtoull(it->second.c_str(), nullptr, 10));
    if (clen > max_body_bytes) {
      err_status = 413;
      return false;
    }
    body_raw.reserve(clen);
    while (body_raw.size() < clen) {
      const ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), clen - body_raw.size()), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
      }
      body_raw.append(tmp, static_cast<std::size_t>(n));
    }
    req.body = std::move(body_raw);
  }
  return true;
}

const char* mime_for_ext(std::string_view ext) {
  if (ext == ".html" || ext == ".htm") return "text/html; charset=utf-8";
  if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
  if (ext == ".css") return "text/css; charset=utf-8";
  if (ext == ".json") return "application/json; charset=utf-8";
  if (ext == ".svg") return "image/svg+xml";
  if (ext == ".png") return "image/png";
  if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
  if (ext == ".webp") return "image/webp";
  if (ext == ".wav") return "audio/wav";
  if (ext == ".mp4") return "video/mp4";
  if (ext == ".ico") return "image/x-icon";
  return "application/octet-stream";
}

// ── Continuous-Batching Multi-Slot GPU Scheduler ─────────────────────────────

struct ChatJob {
  bool raw_prompt{false};
  bool warm_only{false};
  bool want_stream{false};
  int requested_bank{-1};  // -1 = automatic prefix-aware & capacity-aware bank routing
  bool force_bank{false};
  int fd{-1};

  std::string raw_prompt_text;
  std::vector<ChatMessage> messages;
  MiniCpmoEngine::DecodedChatMedia media;
  GenerateParams params;

  bool prompt_prepared{false};
  MiniCpmoEngine::PreparedPrompt prep;
  MiniCpmoEngine::ActiveGenState gen;

  bool sse_headers_sent{false};
  std::atomic<bool> sse_broken{false};
  std::atomic<bool> cancelled{false};
  std::unique_ptr<MiniCpmoSseStreamer> streamer;

  std::mutex done_mu;
  std::condition_variable done_cv;
  bool done{false};
  int http_status{200};
  std::string resp_json;
  std::string err_msg;
};

struct HiPriJob {
  enum class Kind {
    DuplexPrepare,
    DuplexStep,
    DuplexReset,
    Reset,
    EncodeAudio,
    EncodeVision,
    TtsCodes,
  } kind{Kind::Reset};

  // Pre-parsed & CPU-decoded inputs
  std::string text;
  std::vector<std::uint32_t> text_tokens;
  std::vector<float> audio_pcm;
  std::vector<std::uint8_t> image_rgb;
  std::uint32_t img_w{0};
  std::uint32_t img_h{0};
  std::uint32_t u32_arg{0};
  float f32_arg1{0.5f};
  float f32_arg2{1.0f};
  bool bool_arg{false};
  int bank_arg{-1};

  std::mutex done_mu;
  std::condition_variable done_cv;
  bool done{false};
  int http_status{200};
  std::string resp_json;
  std::string err_msg;
};

struct SseEmitCtx {
  ChatJob* job{nullptr};
  std::atomic<bool>* stop_flag{nullptr};
};

bool direct_sse_emit(void* user, const char* data, std::size_t len) noexcept {
  auto* ctx = static_cast<SseEmitCtx*>(user);
  if (!ctx || !ctx->job) return false;
  if (ctx->job->sse_broken.load(std::memory_order_acquire) ||
      ctx->job->cancelled.load(std::memory_order_acquire) ||
      (ctx->stop_flag && ctx->stop_flag->load(std::memory_order_acquire))) {
    ctx->job->sse_broken.store(true, std::memory_order_release);
    return false;
  }
  constexpr const char* kPfx = "data: ";
  constexpr const char* kSfx = "\n\n";
  if (!send_all(ctx->job->fd, kPfx, 6) || !send_all(ctx->job->fd, data, len) ||
      !send_all(ctx->job->fd, kSfx, 2)) {
    ctx->job->sse_broken.store(true, std::memory_order_release);
    ctx->job->cancelled.store(true, std::memory_order_release);
    return false;
  }
  return true;
}

std::string build_timing_json(const GenerateResult& out) {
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
  return timing_ss.str();
}

std::string build_chat_completion_json(const GenerateResult& out, std::string_view model_id,
                                       const std::string& timing_json) {
  std::ostringstream oss;
  oss << std::setprecision(6)
      << "{\"id\":\"chatcmpl-glitter-minicpmo\",\"object\":\"chat.completion\","
      << "\"model\":\"" << json::escape(model_id) << "\",\"choices\":[{\"index\":0,\"message\":{"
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
  return oss.str();
}

class OmniScheduler {
 public:
  OmniScheduler(MiniCpmoEngine& engine, void* stream, const OmniServerConfig& cfg)
      : engine_(engine),
        stream_(stream),
        cfg_(cfg),
        num_banks_(std::max(1, engine.kv_bank_count())),
        max_concurrent_(std::clamp<int>(static_cast<int>(cfg.max_concurrent), 1, num_banks_)) {}

  void start() {
    shutdown_.store(false, std::memory_order_release);
    worker_ = std::thread([this]() { run_loop(); });
  }

  void request_shutdown() {
    shutdown_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& j : active_jobs_) j->cancelled.store(true, std::memory_order_release);
      for (auto& j : chat_queue_) j->cancelled.store(true, std::memory_order_release);
    }
    cv_.notify_all();
  }

  void join() {
    if (worker_.joinable()) worker_.join();
  }

  bool submit_chat(std::shared_ptr<ChatJob> job) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (shutdown_.load(std::memory_order_acquire)) return false;
      if (chat_queue_.size() >= cfg_.max_queue) return false;
      chat_queue_.push_back(std::move(job));
      queued_count_.store(chat_queue_.size() + hi_queue_.size(), std::memory_order_release);
      total_requests_.fetch_add(1u, std::memory_order_relaxed);
    }
    cv_.notify_one();
    return true;
  }

  bool submit_hi(std::shared_ptr<HiPriJob> job) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (shutdown_.load(std::memory_order_acquire)) return false;
      if (hi_queue_.size() >= cfg_.max_queue) return false;
      if (job->kind == HiPriJob::Kind::DuplexPrepare || job->kind == HiPriJob::Kind::DuplexStep) {
        duplex_pending_bank0_.store(true, std::memory_order_release);
      }
      hi_queue_.push_back(std::move(job));
      queued_count_.store(chat_queue_.size() + hi_queue_.size(), std::memory_order_release);
      total_requests_.fetch_add(1u, std::memory_order_relaxed);
    }
    cv_.notify_one();
    return true;
  }

  void trigger_barge_in() noexcept { engine_.duplex_barge_in(); }

  std::size_t active_requests() const noexcept { return active_count_.load(std::memory_order_acquire); }
  std::size_t active_batch_size() const noexcept {
    return active_batch_.load(std::memory_order_acquire);
  }
  std::size_t queued_requests() const noexcept { return queued_count_.load(std::memory_order_acquire); }
  bool duplex_active() const noexcept { return duplex_pinned_bank0_.load(std::memory_order_acquire); }
  std::uint64_t total_requests() const noexcept {
    return total_requests_.load(std::memory_order_relaxed);
  }
  std::uint64_t single_decode_steps() const noexcept {
    return single_steps_.load(std::memory_order_relaxed);
  }
  std::uint64_t batched_decode_steps() const noexcept {
    return batched_steps_.load(std::memory_order_relaxed);
  }
  int max_concurrent() const noexcept { return max_concurrent_; }

 private:
  void complete_chat(std::shared_ptr<ChatJob>& job, int status, std::string resp_or_err) {
    if (job->gen.bank >= 0 && job->gen.bank < num_banks_) {
      bank_in_use_[job->gen.bank] = false;
      job->gen.bank = -1;
    }
    {
      std::lock_guard<std::mutex> lk(job->done_mu);
      job->http_status = status;
      if (status == 200) job->resp_json = std::move(resp_or_err);
      else job->err_msg = std::move(resp_or_err);
      job->done = true;
    }
    job->done_cv.notify_one();
  }

  void complete_hi(std::shared_ptr<HiPriJob>& job, int status, std::string resp_or_err) {
    {
      std::lock_guard<std::mutex> lk(job->done_mu);
      job->http_status = status;
      if (status == 200) job->resp_json = std::move(resp_or_err);
      else job->err_msg = std::move(resp_or_err);
      job->done = true;
    }
    job->done_cv.notify_one();
  }

  void finalize_finished_chat(std::shared_ptr<ChatJob>& job) {
    engine_.finish_active_gen(job->gen, stream_);
    const std::string timing_json = build_timing_json(job->gen.out);
    if (job->want_stream && job->sse_headers_sent) {
      if (!job->sse_broken.load(std::memory_order_acquire) && job->streamer) {
        if (job->gen.out.finish_reason == "interrupted") (void)job->streamer->emit_interrupted();
        else {
          (void)job->streamer->emit_finish(job->gen.out.finish_reason, job->gen.out.prompt_tokens,
                                           job->gen.out.completion_tokens,
                                           job->gen.out.cached_tokens, timing_json);
        }
      }
      if (!job->sse_broken.load(std::memory_order_acquire)) {
        constexpr const char* kDone = "data: [DONE]\n\n";
        (void)send_all(job->fd, kDone, std::strlen(kDone));
      }
      complete_chat(job, 200, {});
    } else {
      complete_chat(job, 200,
                    build_chat_completion_json(job->gen.out, cfg_.model_id, timing_json));
    }
  }

  void fail_active_chat(std::shared_ptr<ChatJob>& job, const std::string& err) {
    if (job->gen.bank >= 0) {
      engine_.finish_active_gen(job->gen, stream_);
    }
    if (job->want_stream && job->sse_headers_sent) {
      if (!job->sse_broken.load(std::memory_order_acquire)) {
        const std::string ev =
            "data: {\"error\":{\"message\":\"" + json::escape(err) + "\"}}\n\n"
            "data: [DONE]\n\n";
        (void)send_all(job->fd, ev.data(), ev.size());
      }
      complete_chat(job, 200, {});
    } else {
      complete_chat(job, 500, err);
    }
  }

  void execute_hi_job(std::shared_ptr<HiPriJob>& job) {
    std::string err;
    switch (job->kind) {
      case HiPriJob::Kind::DuplexPrepare: {
        duplex_pinned_bank0_.store(true, std::memory_order_release);
        duplex_pending_bank0_.store(false, std::memory_order_release);
        if (!engine_.duplex_prepare(job->text, job->u32_arg, stream_, &err)) {
          complete_hi(job, 500, err.empty() ? "duplex_prepare failed" : err);
        } else {
          complete_hi(job, 200, "{\"ok\":true,\"kv_bank\":0}");
        }
        return;
      }
      case HiPriJob::Kind::DuplexStep: {
        duplex_pinned_bank0_.store(true, std::memory_order_release);
        duplex_pending_bank0_.store(false, std::memory_order_release);
        DuplexUnitResult dr;
        if (!engine_.duplex_step(job->audio_pcm.empty() ? nullptr : job->audio_pcm.data(),
                                 job->audio_pcm.size(),
                                 job->image_rgb.empty() ? nullptr : job->image_rgb.data(),
                                 job->img_w, job->img_h, job->u32_arg, job->f32_arg1,
                                 job->bool_arg, dr, stream_, &err, job->f32_arg2)) {
          complete_hi(job, 500, err.empty() ? "duplex_step failed" : err);
          return;
        }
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
        complete_hi(job, 200, oss.str());
        return;
      }
      case HiPriJob::Kind::DuplexReset: {
        engine_.duplex_reset(stream_);
        duplex_pinned_bank0_.store(false, std::memory_order_release);
        duplex_pending_bank0_.store(false, std::memory_order_release);
        complete_hi(job, 200, "{\"ok\":true}");
        return;
      }
      case HiPriJob::Kind::Reset: {
        if (job->bank_arg >= 0) {
          if (job->bank_arg >= num_banks_) {
            complete_hi(job, 400, "Invalid kv_bank index");
            return;
          }
          if (bank_in_use_[job->bank_arg]) {
            complete_hi(job, 409, "Requested KV bank is currently in use");
            return;
          }
          engine_.reset_cache(stream_, job->bank_arg);
          if (job->bank_arg == 0) duplex_pinned_bank0_.store(false, std::memory_order_release);
        } else {
          for (int b = 0; b < num_banks_; ++b) {
            if (!bank_in_use_[b]) {
              if (b == 0 && duplex_pinned_bank0_.load(std::memory_order_acquire) && !job->bool_arg) {
                continue;  // Preserve active duplex call unless force=true or /v1/duplex/reset
              }
              engine_.reset_cache(stream_, b);
              if (b == 0) duplex_pinned_bank0_.store(false, std::memory_order_release);
            }
          }
        }
        complete_hi(job, 200, "{\"ok\":true}");
        return;
      }
      case HiPriJob::Kind::EncodeAudio: {
        const auto t0 = std::chrono::steady_clock::now();
        const void* d_out = nullptr;
        std::uint32_t n_tok = 0u;
        if (!engine_.audio_encoder().encode_pcm_16k(job->audio_pcm.data(), job->audio_pcm.size(),
                                                    job->bool_arg, d_out, n_tok, stream_, &err)) {
          complete_hi(job, 500, err.empty() ? "encode_audio failed" : err);
          return;
        }
#if GLITTER_HAS_CUDA
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
#endif
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream oss;
        oss << std::setprecision(6) << "{\"tokens\":" << n_tok
            << ",\"dim\":" << WhisperAudioEncoder::kOutDim
            << ",\"samples_16k\":" << job->audio_pcm.size() << ",\"ms\":" << ms << "}";
        complete_hi(job, 200, oss.str());
        return;
      }
      case HiPriJob::Kind::EncodeVision: {
        const auto t0 = std::chrono::steady_clock::now();
        const void* d_out = nullptr;
        std::uint32_t total_toks = 0u;
        CanvasImageSpec spec;
        if (!engine_.vision_encoder().encode_rgb_hd(job->image_rgb.data(), job->img_w, job->img_h,
                                                    job->u32_arg, d_out, total_toks, spec, stream_,
                                                    &err)) {
          complete_hi(job, 500, err.empty() ? "encode_vision failed" : err);
          return;
        }
#if GLITTER_HAS_CUDA
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
#endif
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream oss;
        oss << std::setprecision(6) << "{\"tokens\":" << total_toks
            << ",\"dim\":" << MiniCpmVisionEncoder::kOutDim << ",\"thumb_h\":" << spec.thumb_h
            << ",\"thumb_w\":" << spec.thumb_w << ",\"rows\":" << spec.rows
            << ",\"cols\":" << spec.cols << ",\"slice_h\":" << spec.slice_h
            << ",\"slice_w\":" << spec.slice_w << ",\"ms\":" << ms << "}";
        complete_hi(job, 200, oss.str());
        return;
      }
      case HiPriJob::Kind::TtsCodes: {
        if (job->bool_arg) engine_.tts_head().reset();
        const void* d_spk = nullptr;
        std::uint32_t n_spk = 0u;
        if (!job->audio_pcm.empty() && engine_.audio_loaded()) {
          if (!engine_.audio_encoder().encode_pcm_16k(job->audio_pcm.data(), job->audio_pcm.size(),
                                                      false, d_spk, n_spk, stream_, &err)) {
            complete_hi(job, 500, err.empty() ? "speaker audio encode failed" : err);
            return;
          }
        }
        std::vector<std::uint32_t> tids = job->text_tokens;
        if (tids.empty() && !job->text.empty()) {
          tids = engine_.tokenizer().encode(job->text, false);
        }
        if (tids.empty()) {
          complete_hi(job, 400, "tts_generate_codes: missing 'text' or 'text_tokens'");
          return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::uint32_t> codes;
        if (!engine_.tts_head().generate_codes(tids, nullptr, job->u32_arg, job->f32_arg1, codes,
                                               stream_, &err, d_spk, n_spk)) {
          complete_hi(job, 500, err.empty() ? "tts_generate_codes failed" : err);
          return;
        }
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream oss;
        oss << std::setprecision(6) << "{\"audio_codes\":[";
        for (std::size_t i = 0; i < codes.size(); ++i) {
          if (i) oss << ",";
          oss << codes[i];
        }
        oss << "],\"count\":" << codes.size() << ",\"ms\":" << ms << "}";
        complete_hi(job, 200, oss.str());
        return;
      }
    }
  }

  // Pick best idle bank for a prepared job (-1 = none currently idle, -2 = permanently impossible).
  int select_bank_for(const ChatJob& job, int& fail_status, std::string& fail_msg) const {
    const std::size_t plen = job.prep.prompt_ids.size();
    const bool dup_pin = duplex_pinned_bank0_.load(std::memory_order_acquire) ||
                         duplex_pending_bank0_.load(std::memory_order_acquire);

    if (job.requested_bank >= 0) {
      const int rb = job.requested_bank;
      if (rb >= num_banks_) {
        fail_status = 400;
        fail_msg = "Requested kv_bank out of range (0.." + std::to_string(num_banks_ - 1) + ")";
        return -2;
      }
      if (rb == 0 && dup_pin && !job.force_bank) {
        fail_status = 409;
        fail_msg =
            "KV bank 0 is pinned by an active full-duplex session; omit kv_bank for automatic "
            "routing or choose kv_bank >= 1";
        return -2;
      }
      if (plen > engine_.bank_max_ctx(rb)) {
        fail_status = 400;
        fail_msg = "Prompt (" + std::to_string(plen) + " tokens) exceeds kv_bank " +
                   std::to_string(rb) + " max_ctx (" + std::to_string(engine_.bank_max_ctx(rb)) +
                   ")";
        return -2;
      }
      return bank_in_use_[rb] ? -1 : rb;
    }

    // Automatic smart routing: check whether ANY non-duplex bank can fit this prompt at all
    std::uint32_t max_eligible_ctx = 0u;
    for (int b = 0; b < num_banks_; ++b) {
      if (b == 0 && dup_pin) continue;
      max_eligible_ctx = std::max(max_eligible_ctx, engine_.bank_max_ctx(b));
    }
    if (plen > max_eligible_ctx) {
      if (dup_pin && plen <= engine_.bank_max_ctx(0)) {
        fail_status = 409;
        fail_msg = "Prompt (" + std::to_string(plen) +
                   " tokens) exceeds secondary slot max_ctx (" + std::to_string(max_eligible_ctx) +
                   ") while Bank 0 is pinned by an active full-duplex session";
      } else {
        fail_status = 400;
        fail_msg = "Prompt (" + std::to_string(plen) + " tokens) exceeds server max_ctx (" +
                   std::to_string(engine_.bank_max_ctx(0)) + ")";
      }
      return -2;
    }

    // Pick best idle eligible bank:
    //  1. Highest exact prefix match length (free KV reuse!)
    //  2. Smallest bank_max_ctx that fits (keeps 262K Bank 0 free for long context & duplex!)
    //  3. Least-recently-used (LRU)
    int best_b = -1;
    std::size_t best_match = 0u;
    std::uint32_t best_cap = UINT32_MAX;
    std::uint64_t best_lru = UINT64_MAX;
    for (int b = 0; b < num_banks_; ++b) {
      if (bank_in_use_[b]) continue;
      if (b == 0 && dup_pin) continue;
      const std::uint32_t cap = engine_.bank_max_ctx(b);
      if (plen > cap) continue;
      const std::size_t match = engine_.bank_prefix_match_len(b, job.prep.prompt_ids);
      bool better = false;
      if (best_b < 0) {
        better = true;
      } else if (match != best_match) {
        better = (match > best_match);
      } else if (cap != best_cap) {
        better = (cap < best_cap);
      } else {
        better = (bank_last_used_[b] < best_lru);
      }
      if (better) {
        best_b = b;
        best_match = match;
        best_cap = cap;
        best_lru = bank_last_used_[b];
      }
    }
    return best_b;
  }

  bool try_admit_chats() {
    bool admitted_any = false;
    std::size_t idx = 0u;
    while (static_cast<int>(active_jobs_.size()) < max_concurrent_) {
      std::shared_ptr<ChatJob> job;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (idx >= chat_queue_.size()) break;
        job = chat_queue_[idx];
      }
      if (job->cancelled.load(std::memory_order_acquire)) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (idx < chat_queue_.size() && chat_queue_[idx] == job) {
            chat_queue_.erase(chat_queue_.begin() + static_cast<std::ptrdiff_t>(idx));
          }
        }
        complete_chat(job, 503, "Request cancelled");
        continue;
      }

      // Prepare prompt once (multimodal vision/audio encoding + tokenization)
      if (!job->prompt_prepared) {
        std::string err;
        bool ok = false;
        if (job->raw_prompt) {
          ok = engine_.prepare_raw_prompt(job->raw_prompt_text, job->prep, &err);
        } else {
          ok = engine_.prepare_chat_prompt(job->messages, &job->media, job->params, job->prep,
                                           stream_, &err);
          job->media.images.clear();
          job->media.audios.clear();
        }
        if (!ok) {
          {
            std::lock_guard<std::mutex> lk(mu_);
            if (idx < chat_queue_.size() && chat_queue_[idx] == job) {
              chat_queue_.erase(chat_queue_.begin() + static_cast<std::ptrdiff_t>(idx));
            }
          }
          complete_chat(job, 400, err.empty() ? "Prompt preparation failed" : err);
          continue;
        }
        job->prompt_prepared = true;
      }

      int fail_status = 400;
      std::string fail_msg;
      const int bank = select_bank_for(*job, fail_status, fail_msg);
      if (bank == -2) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (idx < chat_queue_.size() && chat_queue_[idx] == job) {
            chat_queue_.erase(chat_queue_.begin() + static_cast<std::ptrdiff_t>(idx));
          }
        }
        complete_chat(job, fail_status, fail_msg);
        continue;
      }
      if (bank < 0) {
        ++idx;  // Bank busy; try next queued request so smaller prompts aren't head-of-line blocked!
        continue;
      }

      // Pop job and bind onto `bank`
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (idx < chat_queue_.size() && chat_queue_[idx] == job) {
          chat_queue_.erase(chat_queue_.begin() + static_cast<std::ptrdiff_t>(idx));
        }
      }

      bank_in_use_[bank] = true;
      bank_last_used_[bank] = ++bank_clock_;

      // Wire streaming callback & cancellation check
      job->params.should_cancel = [j = job.get(), stop = &shutdown_]() {
        return j->cancelled.load(std::memory_order_acquire) ||
               stop->load(std::memory_order_acquire);
      };
      if (job->want_stream) {
        auto sctx = std::make_shared<SseEmitCtx>(SseEmitCtx{job.get(), &shutdown_});
        StreamSink sink{direct_sse_emit, sctx.get()};
        const bool start_th = !job->raw_prompt && job->prep.start_in_thinking;
        job->streamer = std::make_unique<MiniCpmoSseStreamer>(sink, cfg_.model_id, start_th);
        job->params.on_token = [j = job.get(), sctx, eng = &engine_](std::uint32_t id,
                                                                      std::string_view piece) {
          return j->streamer->on_token(id, piece, eng->tokenizer());
        };
      }

      std::string err;
      if (!engine_.begin_active_gen(bank, std::move(job->prep), job->params, job->gen, stream_,
                                    &err)) {
        bank_in_use_[bank] = false;
        complete_chat(job, 400, err.empty() ? "begin_active_gen failed" : err);
        continue;
      }

      if (job->want_stream) {
        constexpr const char* kSseHdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(job->fd, kSseHdr, std::strlen(kSseHdr))) {
          job->sse_broken.store(true, std::memory_order_release);
          job->cancelled.store(true, std::memory_order_release);
          engine_.finish_active_gen(job->gen, stream_);
          complete_chat(job, 200, {});
          continue;
        }
        job->sse_headers_sent = true;
      }

      active_jobs_.push_back(std::move(job));
      admitted_any = true;
    }
    return admitted_any;
  }

  void run_loop() {
    while (true) {
      // 1. Drain high-priority queue (full-duplex ticks, encode, TTS, reset) FIRST!
      bool did_work = false;
      while (!shutdown_.load(std::memory_order_acquire)) {
        std::shared_ptr<HiPriJob> hj;
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (hi_queue_.empty()) break;
          // If duplex needs Bank 0 while a chat currently holds Bank 0, let Bank 0 finish its
          // decode/prefill steps cleanly instead of clobbering it mid-flight!
          const auto k = hi_queue_.front()->kind;
          if ((k == HiPriJob::Kind::DuplexPrepare || k == HiPriJob::Kind::DuplexStep ||
               k == HiPriJob::Kind::DuplexReset) &&
              bank_in_use_[0]) {
            break;
          }
          hj = std::move(hi_queue_.front());
          hi_queue_.pop_front();
          queued_count_.store(chat_queue_.size() + hi_queue_.size(), std::memory_order_release);
        }
        execute_hi_job(hj);
        did_work = true;
      }

      // 2. Shutdown teardown: abort all active & queued jobs cleanly so HTTP threads exit!
      if (shutdown_.load(std::memory_order_acquire)) {
        for (auto& j : active_jobs_) {
          j->cancelled.store(true, std::memory_order_release);
          finalize_finished_chat(j);
        }
        active_jobs_.clear();
        std::deque<std::shared_ptr<ChatJob>> cq;
        std::deque<std::shared_ptr<HiPriJob>> hq;
        {
          std::lock_guard<std::mutex> lk(mu_);
          cq.swap(chat_queue_);
          hq.swap(hi_queue_);
          queued_count_.store(0u, std::memory_order_release);
        }
        for (auto& j : cq) complete_chat(j, 503, "Server shutting down");
        for (auto& j : hq) complete_hi(j, 503, "Server shutting down");
        active_count_.store(0u, std::memory_order_release);
        active_batch_.store(0u, std::memory_order_release);
        break;
      }

      // 3. Admit waiting chat/completion jobs onto available idle KV banks
      if (try_admit_chats()) did_work = true;

      // Update live telemetry
      {
        std::lock_guard<std::mutex> lk(mu_);
        queued_count_.store(chat_queue_.size() + hi_queue_.size(), std::memory_order_release);
      }
      active_count_.store(active_jobs_.size(), std::memory_order_release);

      // 4. Advance ONE chunk of prefill (Shortest-Remaining-Prefill-First so tiny interactive
      //    prompts never wait behind a multi-second 256K document prefill!).
      bool has_other_work =
          (active_jobs_.size() > 1u) || (queued_count_.load(std::memory_order_acquire) > 0u);
      std::size_t best_pf_idx = active_jobs_.size();
      std::uint32_t best_pf_rem = UINT32_MAX;
      for (std::size_t i = 0; i < active_jobs_.size(); ++i) {
        auto& job = active_jobs_[i];
        if (job->gen.phase == MiniCpmoEngine::ActiveGenState::Phase::Prefill) {
          const std::uint32_t tot = static_cast<std::uint32_t>(job->gen.prep.prompt_ids.size());
          const std::uint32_t rem = (tot > job->gen.prefill_cur) ? (tot - job->gen.prefill_cur) : 0u;
          if (rem < best_pf_rem) {
            best_pf_rem = rem;
            best_pf_idx = i;
          }
        }
      }
      if (best_pf_idx < active_jobs_.size()) {
        auto& job = active_jobs_[best_pf_idx];
        const std::uint32_t pf_chunk =
            has_other_work ? std::min(4096u, engine_.config().prefill_chunk)
                           : engine_.config().prefill_chunk;
        std::string err;
        if (!engine_.step_active_prefill(job->gen, pf_chunk, stream_, &err)) {
          fail_active_chat(job, err.empty() ? "prefill failed" : err);
          active_jobs_.erase(active_jobs_.begin() + static_cast<std::ptrdiff_t>(best_pf_idx));
        } else if (job->gen.phase == MiniCpmoEngine::ActiveGenState::Phase::Done) {
          finalize_finished_chat(job);
          active_jobs_.erase(active_jobs_.begin() + static_cast<std::ptrdiff_t>(best_pf_idx));
        }
        did_work = true;
      }

      // 5. Advance ONE decode step across ALL active decoders simultaneously!
      std::vector<std::shared_ptr<ChatJob>> decoders;
      std::vector<MiniCpmoEngine::ActiveGenState*> gen_ptrs;
      decoders.reserve(active_jobs_.size());
      gen_ptrs.reserve(active_jobs_.size());
      for (auto& job : active_jobs_) {
        if (job->gen.phase == MiniCpmoEngine::ActiveGenState::Phase::Decode) {
          decoders.push_back(job);
          gen_ptrs.push_back(&job->gen);
        }
      }
      active_batch_.store(gen_ptrs.size(), std::memory_order_release);

      if (!gen_ptrs.empty()) {
        std::string err;
        bool ok = false;
        if (gen_ptrs.size() == 1u) {
          ok = engine_.step_active_decode_single(*gen_ptrs[0], stream_, &err);
          single_steps_.fetch_add(1u, std::memory_order_relaxed);
        } else {
          ok = engine_.step_active_decode_batched(
              gen_ptrs.data(), static_cast<std::uint32_t>(gen_ptrs.size()), stream_, &err);
          batched_steps_.fetch_add(1u, std::memory_order_relaxed);
        }
        if (!ok) {
          for (auto& dj : decoders) fail_active_chat(dj, err.empty() ? "decode failed" : err);
          active_jobs_.erase(
              std::remove_if(active_jobs_.begin(), active_jobs_.end(),
                             [&](const std::shared_ptr<ChatJob>& j) {
                               return std::find(decoders.begin(), decoders.end(), j) !=
                                      decoders.end();
                             }),
              active_jobs_.end());
        } else {
          for (auto it = active_jobs_.begin(); it != active_jobs_.end();) {
            if ((*it)->gen.phase == MiniCpmoEngine::ActiveGenState::Phase::Done) {
              finalize_finished_chat(*it);
              it = active_jobs_.erase(it);
            } else {
              ++it;
            }
          }
        }
        did_work = true;
      }

      active_count_.store(active_jobs_.size(), std::memory_order_release);
      if (active_jobs_.empty()) active_batch_.store(0u, std::memory_order_release);

      if (!did_work) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!shutdown_.load(std::memory_order_acquire) && hi_queue_.empty() &&
            chat_queue_.empty() && active_jobs_.empty()) {
          cv_.wait(lk, [&]() {
            return shutdown_.load(std::memory_order_acquire) || !hi_queue_.empty() ||
                   !chat_queue_.empty();
          });
        } else if (!shutdown_.load(std::memory_order_acquire) && active_jobs_.empty()) {
          cv_.wait_for(lk, std::chrono::milliseconds(5));
        }
      }
    }
  }

  MiniCpmoEngine& engine_;
  void* stream_{nullptr};
  OmniServerConfig cfg_;
  int num_banks_{1};
  int max_concurrent_{1};

  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<bool> shutdown_{false};
  std::deque<std::shared_ptr<ChatJob>> chat_queue_;
  std::deque<std::shared_ptr<HiPriJob>> hi_queue_;
  std::vector<std::shared_ptr<ChatJob>> active_jobs_;

  bool bank_in_use_[MiniCpmoEngine::kMaxBanks]{};
  std::uint64_t bank_last_used_[MiniCpmoEngine::kMaxBanks]{};
  std::uint64_t bank_clock_{0};
  std::atomic<bool> duplex_pinned_bank0_{false};
  std::atomic<bool> duplex_pending_bank0_{false};

  std::atomic<std::size_t> active_count_{0};
  std::atomic<std::size_t> active_batch_{0};
  std::atomic<std::size_t> queued_count_{0};
  std::atomic<std::uint64_t> total_requests_{0};
  std::atomic<std::uint64_t> single_steps_{0};
  std::atomic<std::uint64_t> batched_steps_{0};
  std::thread worker_;
};

// ── Server State & Request Parsing Helpers ───────────────────────────────────

struct ServerState {
  OmniServerConfig cfg;
  MiniCpmoEngine* engine{nullptr};
  OmniScheduler* scheduler{nullptr};
  std::string static_engine_json;
  double load_secs{0.0};
  std::chrono::steady_clock::time_point start_tp;
  std::filesystem::path web_root;
  bool has_web_root{false};

  std::mutex workers_mu;
  std::condition_variable workers_cv;
  std::uint32_t active_workers{0};
};

bool check_auth(const ServerState& st, const HttpRequest& req) {
  if (st.cfg.api_key.empty()) return true;
  auto it = req.headers.find("authorization");
  if (it == req.headers.end()) return false;
  std::string_view v = trim_ws(it->second);
  if (v.size() <= 7 || to_lower_ascii(v.substr(0, 7)) != "bearer ") return false;
  return const_time_eq(trim_ws(v.substr(7)), st.cfg.api_key);
}

bool serve_static_file(int fd, const ServerState& st, std::string_view req_path) {
  if (!st.has_web_root) return false;
  namespace fs = std::filesystem;
  std::string rel(req_path);
  if (rel.empty() || rel == "/") rel = "/index.html";
  if (rel.find("..") != std::string::npos || rel.find('\0') != std::string::npos) return false;
  while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());

  std::error_code ec;
  const fs::path cand = fs::weakly_canonical(st.web_root / rel, ec);
  if (ec) return false;
  const std::string root_s = st.web_root.string();
  const std::string cand_s = cand.string();
  if (cand_s.rfind(root_s, 0) != 0 || !fs::is_regular_file(cand, ec)) return false;

  std::ifstream ifs(cand, std::ios::binary);
  if (!ifs) return false;
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string content = ss.str();
  const std::string ext = to_lower_ascii(cand.extension().string());
  send_http(fd, 200, "OK", mime_for_ext(ext), content);
  return true;
}

bool parse_chat_job(bool raw_prompt, bool warm_only, std::string_view payload, ChatJob& job,
                    std::string& err_out) {
  JVal root;
  JParser jp{payload.data(), payload.data() + payload.size()};
  if (!jp.parse(root) || root.kind != JVal::Object) {
    err_out = "Invalid JSON payload";
    return false;
  }
  job.raw_prompt = raw_prompt;
  job.warm_only = warm_only;
  if (!warm_only) {
    if (const auto* s = root.get("stream"); s && s->kind == JVal::Bool) job.want_stream = s->bval;
  }
  if (const auto* v = root.get("kv_bank"); v && v->kind == JVal::Number) {
    job.requested_bank = static_cast<int>(v->nval);
  }
  if (const auto* v = root.get("force_bank"); v && v->kind == JVal::Bool) {
    job.force_bank = v->bval;
  }

  auto& params = job.params;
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

  if (raw_prompt) {
    const auto* pr = root.get("prompt");
    if (!pr || pr->kind != JVal::String) {
      err_out = "Missing 'prompt'";
      return false;
    }
    job.raw_prompt_text = pr->sval;
    return true;
  }

  if (const auto* ms = root.get("messages"); ms && ms->kind == JVal::Array) {
    for (const auto& item : ms->arr) {
      if (item.kind != JVal::Object) continue;
      ChatMessage cm;
      if (const auto* r = item.get("role"); r && r->kind == JVal::String) cm.role = r->sval;
      if (const auto* c = item.get("content")) {
        if (c->kind == JVal::String) {
          cm.content = c->sval;
        } else if (c->kind == JVal::Array) {
          for (const auto& part : c->arr) {
            if (part.kind == JVal::String) {
              cm.parts.push_back(ContentPart{ContentPart::Kind::Text, part.sval, {}});
            } else if (part.kind == JVal::Object) {
              const auto* pt = part.get("type");
              const std::string ptype = (pt && pt->kind == JVal::String) ? pt->sval : "";
              if (ptype == "image_url" || ptype == "image") {
                std::string murl;
                if (const auto* iu = part.get("image_url")) {
                  if (iu->kind == JVal::String) murl = iu->sval;
                  else if (iu->kind == JVal::Object) {
                    if (const auto* u = iu->get("url"); u && u->kind == JVal::String) murl = u->sval;
                  }
                } else if (const auto* u = part.get("url"); u && u->kind == JVal::String) {
                  murl = u->sval;
                } else if (const auto* im = part.get("image"); im && im->kind == JVal::String) {
                  murl = im->sval;
                }
                cm.parts.push_back(ContentPart{ContentPart::Kind::Image, {}, std::move(murl)});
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
                    if (const auto* u = au->get("url"); u && u->kind == JVal::String) murl = u->sval;
                  }
                } else if (const auto* d = part.get("data"); d && d->kind == JVal::String) {
                  murl = d->sval;
                }
                cm.parts.push_back(ContentPart{ContentPart::Kind::Audio, {}, std::move(murl)});
              } else if (const auto* t = part.get("text"); t && t->kind == JVal::String) {
                cm.parts.push_back(ContentPart{ContentPart::Kind::Text, t->sval, {}});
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
          ToolCall tc;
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
      job.messages.push_back(std::move(cm));
    }
  } else if (const auto* pr = root.get("prompt"); pr && pr->kind == JVal::String) {
    job.messages.push_back(ChatMessage{"user", pr->sval, {}, {}, {}, {}, {}});
  } else {
    err_out = "Missing 'messages' or 'prompt'";
    return false;
  }

  // Decode base64/file multimodal payloads right here on the HTTP thread in parallel!
  return MiniCpmoEngine::decode_chat_media(job.messages, job.media, &err_out);
}

void handle_connection(int fd, ServerState* st) {
  struct CleanupGuard {
    int fd;
    ServerState* st;
    ~CleanupGuard() {
      if (fd >= 0) ::close(fd);
      {
        std::lock_guard<std::mutex> lk(st->workers_mu);
        if (st->active_workers > 0u) --st->active_workers;
      }
      st->workers_cv.notify_all();
    }
  } guard{fd, st};

  int nodelay = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  timeval rtv{};
  rtv.tv_sec = 120;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
  timeval stv{};
  stv.tv_sec = 30;
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

  HttpRequest req;
  int err_status = 400;
  if (!read_http_request(fd, st->cfg.max_body_bytes, req, err_status)) {
    if (err_status == 413) send_json_error(fd, 413, "Payload Too Large", "Request body too large");
    return;
  }

  if (req.method == "OPTIONS") {
    send_http(fd, 204, "No Content", "text/plain", {});
    return;
  }

  // Lock-free health endpoint (never blocked by GPU work!)
  if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
    const double up_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - st->start_tp).count();
    const std::size_t act = st->scheduler->active_requests();
    const std::size_t bat = st->scheduler->active_batch_size();
    const std::size_t qd = st->scheduler->queued_requests();
    std::ostringstream oss;
    oss << std::setprecision(4) << "{\"ok\":true,\"service\":\"sparkomni\",\"model\":\""
        << json::escape(st->cfg.model_id) << "\",\"busy\":" << (act > 0u ? "true" : "false")
        << ",\"max_concurrent\":" << st->scheduler->max_concurrent()
        << ",\"active_requests\":" << act << ",\"active_batch_size\":" << bat
        << ",\"queued_requests\":" << qd
        << ",\"duplex_active\":" << (st->scheduler->duplex_active() ? "true" : "false")
        << ",\"total_requests\":" << st->scheduler->total_requests()
        << ",\"single_decode_steps\":" << st->scheduler->single_decode_steps()
        << ",\"batched_decode_steps\":" << st->scheduler->batched_decode_steps()
        << ",\"load_secs\":" << st->load_secs << ",\"uptime_s\":" << up_s
        << ",\"web_ui\":" << (st->has_web_root ? "true" : "false")
        << ",\"engine\":" << st->static_engine_json << "}";
    send_http(fd, 200, "OK", "application/json", oss.str());
    return;
  }

  // Static web studio files (unauthenticated HTML/JS/CSS when --web-dir is enabled)
  if (req.method == "GET" && req.path != "/v1/models" && req.path.rfind("/v1/", 0) != 0) {
    if (serve_static_file(fd, *st, req.path)) return;
    if (req.path == "/") {
      send_http(fd, 200, "OK", "text/plain",
                "SparkOmni native Glitter server is running. Pass --web-dir to serve the studio UI.\n");
      return;
    }
    send_json_error(fd, 404, "Not Found", "Not found");
    return;
  }

  if (!check_auth(*st, req)) {
    send_json_error(fd, 401, "Unauthorized", "Invalid or missing bearer API key");
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":["
        << "{\"id\":\"" << json::escape(st->cfg.model_id)
        << "\",\"object\":\"model\",\"owned_by\":\"enntity\"},"
        << "{\"id\":\"minicpm-o-5.5\",\"object\":\"model\",\"owned_by\":\"openbmb\"}]}";
    send_http(fd, 200, "OK", "application/json", oss.str());
    return;
  }

  // Lock-free instant barge-in (never blocks on GPU!)
  if (req.method == "POST" &&
      (req.path == "/v1/duplex/barge_in" || req.path == "/v1/barge_in")) {
    st->scheduler->trigger_barge_in();
    send_http(fd, 200, "OK", "application/json", "{\"ok\":true,\"barge_in\":true}");
    return;
  }

  if (req.method != "POST") {
    send_json_error(fd, 405, "Method Not Allowed", "Expected GET or POST");
    return;
  }

  // Chat / Completions / Warm -> continuous-batching scheduler
  if (req.path == "/v1/chat/completions" || req.path == "/v1/chat" ||
      req.path == "/v1/completions" || req.path == "/v1/generate" || req.path == "/v1/warm") {
    const bool raw = (req.path == "/v1/completions" || req.path == "/v1/generate");
    const bool warm = (req.path == "/v1/warm");
    auto job = std::make_shared<ChatJob>();
    job->fd = fd;
    std::string parse_err;
    if (!parse_chat_job(raw, warm, req.body, *job, parse_err)) {
      send_json_error(fd, 400, "Bad Request", parse_err);
      return;
    }
    if (!st->scheduler->submit_chat(job)) {
      send_json_error(fd, 429, "Too Many Requests",
                      "Server request queue is full; please retry shortly",
                      "Retry-After: 1\r\n");
      return;
    }
    std::unique_lock<std::mutex> lk(job->done_mu);
    job->done_cv.wait(lk, [&]() { return job->done; });
    if (job->want_stream && job->sse_headers_sent) return;  // Streamed directly to fd
    if (job->http_status != 200) {
      send_json_error(fd, job->http_status, http_reason_for(job->http_status),
                      job->err_msg.empty() ? "request failed" : job->err_msg);
      return;
    }
    send_http(fd, 200, "OK", "application/json", job->resp_json);
    return;
  }

  // High-priority control / duplex / multimodal utility routes
  auto hj = std::make_shared<HiPriJob>();
  JVal root;
  if (!req.body.empty()) {
    JParser jp{req.body.data(), req.body.data() + req.body.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      send_json_error(fd, 400, "Bad Request", "Invalid JSON payload");
      return;
    }
  } else {
    root.kind = JVal::Object;
  }

  std::string err;
  if (req.path == "/v1/duplex/prepare") {
    hj->kind = HiPriJob::Kind::DuplexPrepare;
    if (const auto* s = root.get("system_prompt"); s && s->kind == JVal::String) hj->text = s->sval;
    if (const auto* f = root.get("force_listen_count"); f && f->kind == JVal::Number) {
      hj->u32_arg = static_cast<std::uint32_t>(std::max(0.0, f->nval));
    }
  } else if (req.path == "/v1/duplex/step") {
    hj->kind = HiPriJob::Kind::DuplexStep;
    if (const auto* a = root.get("audio"); a && a->kind == JVal::String && !a->sval.empty()) {
      if (!decode_audio_uri_or_path(a->sval, hj->audio_pcm, &err)) {
        send_json_error(fd, 400, "Bad Request", err);
        return;
      }
    }
    if (const auto* im = root.get("image"); im && im->kind == JVal::String && !im->sval.empty()) {
      if (!decode_image_uri_or_path(im->sval, hj->img_w, hj->img_h, hj->image_rgb, &err)) {
        send_json_error(fd, 400, "Bad Request", err);
        return;
      }
    }
    hj->u32_arg = 32u;
    if (const auto* v = root.get("max_speak_tokens"); v && v->kind == JVal::Number) {
      hj->u32_arg = static_cast<std::uint32_t>(std::max(1.0, v->nval));
    }
    hj->f32_arg1 = 0.5f;
    if (const auto* v = root.get("speak_threshold"); v && v->kind == JVal::Number) {
      hj->f32_arg1 = static_cast<float>(v->nval);
    }
    hj->f32_arg2 = 1.0f;
    if (const auto* v = root.get("listen_prob_scale"); v && v->kind == JVal::Number) {
      hj->f32_arg2 = static_cast<float>(v->nval);
    }
    hj->bool_arg = true;
    if (const auto* v = root.get("generate_tts_codes"); v && v->kind == JVal::Bool) {
      hj->bool_arg = v->bval;
    }
  } else if (req.path == "/v1/duplex/reset") {
    hj->kind = HiPriJob::Kind::DuplexReset;
  } else if (req.path == "/v1/reset") {
    hj->kind = HiPriJob::Kind::Reset;
    if (const auto* v = root.get("kv_bank"); v && v->kind == JVal::Number) {
      hj->bank_arg = static_cast<int>(v->nval);
    }
    if (const auto* v = root.get("force"); v && v->kind == JVal::Bool) hj->bool_arg = v->bval;
  } else if (req.path == "/v1/audio/encode") {
    hj->kind = HiPriJob::Kind::EncodeAudio;
    const auto* a = root.get("audio");
    if (!a || a->kind != JVal::String || a->sval.empty()) {
      send_json_error(fd, 400, "Bad Request", "encode_audio: missing 'audio'");
      return;
    }
    if (!decode_audio_uri_or_path(a->sval, hj->audio_pcm, &err)) {
      send_json_error(fd, 400, "Bad Request", err);
      return;
    }
    if (const auto* stv_b = root.get("streaming"); stv_b && stv_b->kind == JVal::Bool) {
      hj->bool_arg = stv_b->bval;
    }
  } else if (req.path == "/v1/vision/encode") {
    hj->kind = HiPriJob::Kind::EncodeVision;
    const auto* im = root.get("image");
    if (!im || im->kind != JVal::String || im->sval.empty()) {
      send_json_error(fd, 400, "Bad Request", "encode_vision: missing 'image'");
      return;
    }
    if (!decode_image_uri_or_path(im->sval, hj->img_w, hj->img_h, hj->image_rgb, &err)) {
      send_json_error(fd, 400, "Bad Request", err);
      return;
    }
    hj->u32_arg = 9u;
    if (const auto* ms_v = root.get("max_slice_nums"); ms_v && ms_v->kind == JVal::Number) {
      hj->u32_arg = static_cast<std::uint32_t>(std::max(0.0, ms_v->nval));
    }
  } else if (req.path == "/v1/audio/codes") {
    hj->kind = HiPriJob::Kind::TtsCodes;
    if (const auto* arr = root.get("text_tokens"); arr && arr->kind == JVal::Array) {
      for (const auto& x : arr->arr) {
        if (x.kind == JVal::Number) {
          hj->text_tokens.push_back(static_cast<std::uint32_t>(std::max(0.0, x.nval)));
        }
      }
    } else if (const auto* txt = root.get("text"); txt && txt->kind == JVal::String) {
      hj->text = txt->sval;
    }
    hj->u32_arg = 250u;
    if (const auto* v = root.get("max_audio_tokens"); v && v->kind == JVal::Number) {
      hj->u32_arg = static_cast<std::uint32_t>(std::max(1.0, v->nval));
    }
    hj->f32_arg1 = 0.8f;
    if (const auto* v = root.get("temperature"); v && v->kind == JVal::Number) {
      hj->f32_arg1 = static_cast<float>(v->nval);
    }
    if (const auto* r = root.get("reset"); r && r->kind == JVal::Bool) hj->bool_arg = r->bval;
    if (const auto* sa = root.get("speaker_audio"); sa && sa->kind == JVal::String && !sa->sval.empty()) {
      if (!decode_audio_uri_or_path(sa->sval, hj->audio_pcm, &err)) {
        send_json_error(fd, 400, "Bad Request", err);
        return;
      }
    }
  } else {
    send_json_error(fd, 404, "Not Found", "Unknown SparkOmni endpoint: " + req.path);
    return;
  }

  if (!st->scheduler->submit_hi(hj)) {
    send_json_error(fd, 429, "Too Many Requests",
                    "Server request queue is full; please retry shortly", "Retry-After: 1\r\n");
    return;
  }
  std::unique_lock<std::mutex> lk(hj->done_mu);
  hj->done_cv.wait(lk, [&]() { return hj->done; });
  if (hj->http_status != 200) {
    send_json_error(fd, hj->http_status, http_reason_for(hj->http_status),
                    hj->err_msg.empty() ? "command failed" : hj->err_msg);
    return;
  }
  send_http(fd, 200, "OK", "application/json", hj->resp_json.empty() ? "{\"ok\":true}" : hj->resp_json);
}

void print_serve_usage() {
  std::printf(
      "Usage: sparkomni-server --model <pack.sparkle> [options]\n"
      "   or: glitter serve-sparkomni --model <pack.sparkle> [options]\n"
      "\n"
      "Options:\n"
      "  --model <pack>           Path to minicpmo-5.5-nvfp4.sparkle directory or sparkle.json\n"
      "  --host <ip>              Bind host (default: 127.0.0.1)\n"
      "  --port <port>            Listen port (default: 8018)\n"
      "  --model-id <id>          Advertised model id (default: sparkomni)\n"
      "  --web-dir <dir>          Serve SparkOmni web studio static files from <dir>\n"
      "  --max-ctx <tokens>       Primary Bank 0 KV max context (default: 262144)\n"
      "  --slot-ctx <tokens>      Concurrent slot (Banks 1..N-1) KV max context (default: 32768)\n"
      "  --max-concurrent <N>     Concurrent KV slots & continuous batch size 1..16 (default: 8)\n"
      "  --chunk <tokens>         Prefill chunk size (default: 16384)\n"
      "  --bg-max-ctx <tokens>    Override Bank 1 KV max context\n"
      "  --aux-max-ctx <tokens>   Override Bank 2 KV max context\n"
      "  --max-queue <N>          Max queued waiting requests before HTTP 429 (default: 64)\n"
      "  --max-connections <N>    Max concurrent HTTP sockets before HTTP 503 (default: 128)\n"
      "  --api-key <secret>       Optional Bearer API key (or SPARKOMNI_API_KEY env)\n"
      "  --quiet                  Suppress startup banner\n");
}

}  // namespace

int run_omni_http_server(const OmniServerConfig& cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  SparklePack pack;
  std::string err;
  if (!SparklePack::load(cfg.pack_path, pack, &err)) {
    std::fprintf(stderr, "[glitter-sparkomni] pack load failed: %s\n", err.c_str());
    return 1;
  }

  GlitFile gf;
  if (!gf.open(pack.weights_path, &err)) {
    std::fprintf(stderr, "[glitter-sparkomni] .glit inspect failed: %s\n", err.c_str());
    return 1;
  }
  const std::size_t weight_bytes = gf.payload_bytes();

  CudaContext cuda;
#if GLITTER_HAS_CUDA
  if (!cuda.init(0, &err)) {
    std::fprintf(stderr, "[glitter-sparkomni] CUDA init failed: %s\n", err.c_str());
    return 1;
  }
  void* stream = static_cast<void*>(cuda.stream());
#else
  void* stream = nullptr;
#endif

  WeightArena weights;
  const std::size_t arena_bytes = weight_bytes + 64ull * 1024ull * 1024ull;
#if GLITTER_HAS_CUDA
  if (!weights.init(arena_bytes, MemKind::Device)) {
#else
  if (!weights.init(arena_bytes, MemKind::HostAligned)) {
#endif
    std::fprintf(stderr, "[glitter-sparkomni] WeightArena init failed (%zu bytes)\n", arena_bytes);
    return 1;
  }

  const auto max_ctx =
      cfg.max_ctx > 0u ? cfg.max_ctx : static_cast<std::uint32_t>(pack.option_int("max_ctx", 262144));
  const auto chunk = cfg.prefill_chunk > 0u
                         ? cfg.prefill_chunk
                         : static_cast<std::uint32_t>(pack.option_int("prefill_chunk", 16384));
  const auto slot_ctx =
      cfg.slot_max_ctx > 0u
          ? cfg.slot_max_ctx
          : static_cast<std::uint32_t>(pack.option_int("slot_max_ctx", 32768));
  const auto bg_ctx = cfg.bg_max_ctx > 0u
                          ? cfg.bg_max_ctx
                          : static_cast<std::uint32_t>(pack.option_int("bg_max_ctx", slot_ctx));
  const auto aux_ctx = cfg.aux_max_ctx > 0u
                           ? cfg.aux_max_ctx
                           : static_cast<std::uint32_t>(pack.option_int("aux_max_ctx", slot_ctx));
  const auto max_conc = std::clamp<std::uint32_t>(
      cfg.max_concurrent > 0u ? cfg.max_concurrent
                              : static_cast<std::uint32_t>(pack.option_int("max_concurrent", 8)),
      1u, static_cast<std::uint32_t>(MiniCpmoEngine::kMaxBanks));

  MiniCpmoEngine engine;
  {
    WeightOwnerScope own(weights, 1);
    if (!engine.load(pack.weights_path, pack.asset("tokenizer"), weights, max_ctx, chunk, &err,
                     pack.asset("dspark"), bg_ctx, aux_ctx, stream, max_conc, slot_ctx)) {
      std::fprintf(stderr, "[glitter-sparkomni] engine load failed: %s\n", err.c_str());
      return 1;
    }
  }

  OmniServerConfig eff_cfg = cfg;
  eff_cfg.max_concurrent = static_cast<std::uint32_t>(engine.kv_bank_count());

  OmniScheduler scheduler(engine, stream, eff_cfg);
  scheduler.start();

  // Build static engine metadata JSON once for lock-free /health
  std::ostringstream ej;
  ej << "{\"arch\":\"minicpmo\",\"model\":\"minicpm-o-5.5\","
     << "\"num_layers\":" << engine.config().num_hidden_layers
     << ",\"max_ctx\":" << engine.config().max_ctx
     << ",\"slot_max_ctx\":" << engine.config().slot_max_ctx
     << ",\"kv_banks\":" << engine.kv_bank_count()
     << ",\"bank_max_ctxs\":[";
  for (int b = 0; b < engine.kv_bank_count(); ++b) {
    if (b) ej << ",";
    ej << engine.bank_max_ctx(b);
  }
  ej << "],\"prefill_chunk\":" << engine.config().prefill_chunk
     << ",\"weight_bytes\":" << engine.weight_bytes()
     << ",\"kv_bytes\":" << engine.kv_bytes()
     << ",\"scratch_bytes\":" << engine.scratch_bytes()
     << ",\"dspark_loaded\":" << (engine.dspark_loaded() ? "true" : "false")
     << ",\"dspark_bytes\":" << engine.dspark_bytes()
     << ",\"audio_loaded\":" << (engine.audio_loaded() ? "true" : "false")
     << ",\"vision_loaded\":" << (engine.vision_loaded() ? "true" : "false")
     << ",\"tts_loaded\":" << (engine.tts_loaded() ? "true" : "false")
     << ",\"fp8_lm_head\":" << (engine.fp8_lm_head() ? "true" : "false")
     << ",\"attention_mode\":\"" << engine.attention_mode() << "\""
     << ",\"cuda_graphs\":" << (engine.cuda_graphs_enabled() ? "true" : "false") << "}";

  ServerState state;
  state.cfg = eff_cfg;
  state.engine = &engine;
  state.scheduler = &scheduler;
  state.static_engine_json = ej.str();
  state.load_secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  state.start_tp = std::chrono::steady_clock::now();

  if (!cfg.web_dir.empty()) {
    std::error_code ec;
    state.web_root = std::filesystem::weakly_canonical(cfg.web_dir, ec);
    state.has_web_root = !ec && std::filesystem::is_directory(state.web_root, ec);
    if (!state.has_web_root) {
      std::fprintf(stderr, "[glitter-sparkomni] warning: --web-dir '%s' not found\n",
                   cfg.web_dir.c_str());
    }
  }

  const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) {
    std::fprintf(stderr, "[glitter-sparkomni] socket() failed: %s\n", std::strerror(errno));
    scheduler.request_shutdown();
    scheduler.join();
    return 1;
  }
  int reuse = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#ifdef SO_REUSEPORT
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEPORT, &reuse, sizeof(reuse));
#endif

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg.port);
  if (cfg.host == "0.0.0.0" || cfg.host.empty()) {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
    std::fprintf(stderr, "[glitter-sparkomni] invalid bind host: %s\n", cfg.host.c_str());
    ::close(listen_fd);
    scheduler.request_shutdown();
    scheduler.join();
    return 1;
  }
  if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::fprintf(stderr, "[glitter-sparkomni] bind(%s:%u) failed: %s\n", cfg.host.c_str(), cfg.port,
                 std::strerror(errno));
    ::close(listen_fd);
    scheduler.request_shutdown();
    scheduler.join();
    return 1;
  }
  if (::listen(listen_fd, 128) < 0) {
    std::fprintf(stderr, "[glitter-sparkomni] listen() failed: %s\n", std::strerror(errno));
    ::close(listen_fd);
    scheduler.request_shutdown();
    scheduler.join();
    return 1;
  }

  g_stop.store(false, std::memory_order_release);
  g_listen_fd.store(listen_fd, std::memory_order_release);
  ::signal(SIGPIPE, SIG_IGN);
  ::signal(SIGINT, handle_signal);
  ::signal(SIGTERM, handle_signal);

  if (!cfg.quiet) {
    std::fprintf(stderr,
                 "[glitter-sparkomni] listening on http://%s:%u in %.2fs (model=%s, "
                 "max_concurrent=%d, bank0=%u, slot_ctx=%u, web=%s)\n",
                 cfg.host.c_str(), cfg.port, state.load_secs, cfg.model_id.c_str(),
                 engine.kv_bank_count(), engine.bank_max_ctx(0),
                 engine.kv_bank_count() > 1 ? engine.bank_max_ctx(1) : 0u,
                 state.has_web_root ? state.web_root.c_str() : "off");
    std::fflush(stderr);
  }

  while (!g_stop.load(std::memory_order_acquire)) {
    sockaddr_in peer{};
    socklen_t peer_len = sizeof(peer);
    const int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (cfd < 0) {
      if (errno == EINTR) continue;
      if (g_stop.load(std::memory_order_acquire)) break;
      continue;
    }

    // Enforce bounded HTTP worker limit before spawning thread
    {
      std::lock_guard<std::mutex> lk(state.workers_mu);
      if (state.active_workers >= state.cfg.max_connections) {
        send_json_error(cfd, 503, "Service Unavailable",
                        "Too many concurrent connections; please retry", "Retry-After: 1\r\n");
        ::close(cfd);
        continue;
      }
      ++state.active_workers;
    }
    try {
      std::thread(handle_connection, cfd, &state).detach();
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(state.workers_mu);
        if (state.active_workers > 0u) --state.active_workers;
      }
      state.workers_cv.notify_all();
      send_json_error(cfd, 503, "Service Unavailable", "Worker thread creation failed");
      ::close(cfd);
    }
  }

  // Graceful race-free shutdown:
  //  1. Close listener socket
  //  2. Cancel & drain GPU scheduler jobs (unblocks all HTTP threads)
  //  3. Wait until EVERY HTTP worker thread has exited before destroying ServerState / engine!
  const int fd = g_listen_fd.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0) ::close(fd);
  scheduler.request_shutdown();
  {
    std::unique_lock<std::mutex> lk(state.workers_mu);
    state.workers_cv.wait(lk, [&]() { return state.active_workers == 0u; });
  }
  scheduler.join();
  engine.unload();
  weights.free_owner(1);
  return 0;
}

int omni_serve_cli_main(int argc, char** argv) {
  OmniServerConfig cfg;
  if (const char* k = std::getenv("SPARKOMNI_API_KEY"); k && *k) cfg.api_key = k;
  if (const char* mc = std::getenv("SPARKOMNI_MAX_CONCURRENT"); mc && *mc) {
    const int v = std::atoi(mc);
    if (v >= 1 && v <= MiniCpmoEngine::kMaxBanks) {
      cfg.max_concurrent = static_cast<std::uint32_t>(v);
    }
  }
  if (const char* sc = std::getenv("SPARKOMNI_SLOT_CTX"); sc && *sc) {
    const unsigned long v = std::strtoul(sc, nullptr, 10);
    if (v >= 256ul) cfg.slot_max_ctx = static_cast<std::uint32_t>(v);
  }

  auto need_val = [&](int& i, std::string_view flag) -> const char* {
    if (i + 1 >= argc) {
      std::fprintf(stderr, "[glitter-sparkomni] %.*s requires a value\n",
                   static_cast<int>(flag.size()), flag.data());
      return nullptr;
    }
    return argv[++i];
  };

  for (int i = 0; i < argc; ++i) {
    const std::string_view a(argv[i]);
    if (a == "-h" || a == "--help") {
      print_serve_usage();
      return 0;
    } else if (a == "--model" || a == "--pack") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.pack_path = v;
    } else if (a == "--host") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.host = v;
    } else if (a == "--port") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.port = static_cast<std::uint16_t>(std::atoi(v));
    } else if (a == "--model-id") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.model_id = v;
    } else if (a == "--web-dir") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.web_dir = v;
    } else if (a == "--max-ctx") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.max_ctx = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--slot-ctx") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.slot_max_ctx = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--max-concurrent") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.max_concurrent = static_cast<std::uint32_t>(
          std::clamp(std::atoi(v), 1, MiniCpmoEngine::kMaxBanks));
    } else if (a == "--chunk") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.prefill_chunk = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--bg-max-ctx") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.bg_max_ctx = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--aux-max-ctx") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.aux_max_ctx = static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (a == "--max-queue") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.max_queue = static_cast<std::uint32_t>(std::max(1, std::atoi(v)));
    } else if (a == "--max-connections") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.max_connections = static_cast<std::uint32_t>(std::max(4, std::atoi(v)));
    } else if (a == "--api-key") {
      const char* v = need_val(i, a);
      if (!v) return 2;
      cfg.api_key = v;
    } else if (a == "--quiet") {
      cfg.quiet = true;
    } else if (!a.empty() && a[0] != '-' && cfg.pack_path.empty()) {
      cfg.pack_path = std::string(a);
    } else {
      std::fprintf(stderr, "[glitter-sparkomni] unknown option: %.*s\n",
                   static_cast<int>(a.size()), a.data());
      return 2;
    }
  }

  if (cfg.pack_path.empty()) {
    print_serve_usage();
    return 2;
  }
  return run_omni_http_server(cfg);
}

}  // namespace glitter::minicpmo

extern "C" GLITTER_SPARKLE_EXPORT int glitter_sparkomni_serve_main(int argc, char** argv) {
  return glitter::minicpmo::omni_serve_cli_main(argc, argv);
}

extern "C" GLITTER_SPARKLE_EXPORT int glitter_sparkle_serve_main(int argc, char** argv) {
  return glitter::minicpmo::omni_serve_cli_main(argc, argv);
}
