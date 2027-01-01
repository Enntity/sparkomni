// SPDX-License-Identifier: Apache-2.0
#include "dspark_minicpmo.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

#include "hot_vocab_minicpmo_49k.hpp"

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::minicpmo {
namespace {

#if GLITTER_HAS_CUDA
inline std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t(255u); }

struct SfEntry {
  std::size_t offset{0};
  std::size_t nbytes{0};
};

bool parse_sf_header(const std::string& path, std::size_t& data_base,
                     std::unordered_map<std::string, SfEntry>& out, std::string* err_out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (err_out) *err_out = "DSpark cannot open " + path;
    return false;
  }
  std::uint64_t hlen = 0;
  f.read(reinterpret_cast<char*>(&hlen), 8);
  if (!f || hlen == 0 || hlen > 64ull * 1024ull * 1024ull) {
    if (err_out) *err_out = "DSpark invalid safetensors header length";
    return false;
  }
  std::string hdr(hlen, '\0');
  f.read(hdr.data(), static_cast<std::streamsize>(hlen));
  if (!f) {
    if (err_out) *err_out = "DSpark truncated safetensors header";
    return false;
  }
  data_base = 8u + static_cast<std::size_t>(hlen);

  auto ws = [&](std::size_t& p) {
    while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\t' || hdr[p] == '\n' || hdr[p] == '\r'))
      ++p;
  };
  auto parse_str = [&](std::size_t& p, std::string& s) -> bool {
    ws(p);
    if (p >= hdr.size() || hdr[p] != '"') return false;
    ++p;
    s.clear();
    while (p < hdr.size() && hdr[p] != '"') {
      if (hdr[p] == '\\' && p + 1 < hdr.size()) ++p;
      s.push_back(hdr[p++]);
    }
    if (p >= hdr.size() || hdr[p] != '"') return false;
    ++p;
    return true;
  };
  auto parse_u64 = [&](std::size_t& p, std::size_t& v) -> bool {
    ws(p);
    if (p >= hdr.size() || hdr[p] < '0' || hdr[p] > '9') return false;
    v = 0;
    while (p < hdr.size() && hdr[p] >= '0' && hdr[p] <= '9')
      v = v * 10u + static_cast<std::size_t>(hdr[p++] - '0');
    return true;
  };
  auto skip = [&](auto&& self, std::size_t& p) -> bool {
    ws(p);
    if (p >= hdr.size()) return false;
    char c = hdr[p];
    if (c == '"') {
      std::string dummy;
      return parse_str(p, dummy);
    }
    if (c == '{') {
      ++p;
      ws(p);
      if (p < hdr.size() && hdr[p] == '}') {
        ++p;
        return true;
      }
      while (p < hdr.size()) {
        std::string k;
        if (!parse_str(p, k)) return false;
        ws(p);
        if (p >= hdr.size() || hdr[p] != ':') return false;
        ++p;
        if (!self(self, p)) return false;
        ws(p);
        if (p < hdr.size() && hdr[p] == ',') {
          ++p;
          continue;
        }
        if (p < hdr.size() && hdr[p] == '}') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    if (c == '[') {
      ++p;
      ws(p);
      if (p < hdr.size() && hdr[p] == ']') {
        ++p;
        return true;
      }
      while (p < hdr.size()) {
        if (!self(self, p)) return false;
        ws(p);
        if (p < hdr.size() && hdr[p] == ',') {
          ++p;
          continue;
        }
        if (p < hdr.size() && hdr[p] == ']') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    while (p < hdr.size() && hdr[p] != ',' && hdr[p] != '}' && hdr[p] != ']' && hdr[p] != ' ' &&
           hdr[p] != '\n' && hdr[p] != '\r' && hdr[p] != '\t')
      ++p;
    return true;
  };

  std::size_t p = 0;
  ws(p);
  if (p >= hdr.size() || hdr[p] != '{') return false;
  ++p;
  while (p < hdr.size()) {
    ws(p);
    if (p < hdr.size() && hdr[p] == '}') break;
    std::string k;
    if (!parse_str(p, k)) return false;
    ws(p);
    if (p >= hdr.size() || hdr[p] != ':') return false;
    ++p;
    ws(p);
    if (k == "__metadata__" || p >= hdr.size() || hdr[p] != '{') {
      if (!skip(skip, p)) return false;
    } else {
      ++p;
      std::size_t o0 = 0, o1 = 0;
      bool got = false;
      while (p < hdr.size()) {
        ws(p);
        if (p < hdr.size() && hdr[p] == '}') {
          ++p;
          break;
        }
        std::string fk;
        if (!parse_str(p, fk)) return false;
        ws(p);
        if (p >= hdr.size() || hdr[p] != ':') return false;
        ++p;
        if (fk == "data_offsets") {
          ws(p);
          if (p >= hdr.size() || hdr[p] != '[') return false;
          ++p;
          if (!parse_u64(p, o0)) return false;
          ws(p);
          if (p >= hdr.size() || hdr[p] != ',') return false;
          ++p;
          if (!parse_u64(p, o1)) return false;
          ws(p);
          if (p >= hdr.size() || hdr[p] != ']') return false;
          ++p;
          got = true;
        } else {
          if (!skip(skip, p)) return false;
        }
        ws(p);
        if (p < hdr.size() && hdr[p] == ',') ++p;
      }
      if (got && o1 >= o0) out[k] = {o0, o1 - o0};
    }
    ws(p);
    if (p < hdr.size() && hdr[p] == ',') ++p;
  }
  return !out.empty();
}

struct DsparkStepHeader {
  std::uint32_t block_toks[MiniCpmoDsparkDrafter::kBlockSize];
  std::uint32_t block_pos[MiniCpmoDsparkDrafter::kBlockSize];
  std::uint32_t ctx_ring_info[2];
  std::uint32_t anchor;
};

struct DsparkHostPinned {
  DsparkStepHeader hdr;
  std::uint32_t draft_toks[MiniCpmoDsparkDrafter::kVerifyBlockSize];
  float draft_conf[MiniCpmoDsparkDrafter::kVerifyBlockSize];
  std::uint32_t ctx_pos0;
};

// Host-side per-instance Hot-LM NVFP4 state (avoids touching header struct layout / ABI!)
struct HotLmNvfp4Meta {
  bool is_nvfp4{false};
  std::uint8_t* scales{nullptr};
  float s2{1.0f};
};
std::unordered_map<const MiniCpmoDsparkDrafter*, HotLmNvfp4Meta>& hot_lm_meta_map() {
  static std::unordered_map<const MiniCpmoDsparkDrafter*, HotLmNvfp4Meta> m;
  return m;
}

// Host-side CUDA graphs for `append_context` (keyed by instance, bank, n_rows in 1..16)
struct CtxAppendGraphState {
  cudaGraphExec_t exec[MiniCpmoDsparkDrafter::kMaxBanks][MiniCpmoDsparkDrafter::kVerifyBlockSize + 1]{};
  const void* taps_ptr[MiniCpmoDsparkDrafter::kMaxBanks][MiniCpmoDsparkDrafter::kVerifyBlockSize + 1]{};
  bool failed[MiniCpmoDsparkDrafter::kMaxBanks][MiniCpmoDsparkDrafter::kVerifyBlockSize + 1]{};
  std::uint32_t warmup[MiniCpmoDsparkDrafter::kMaxBanks][MiniCpmoDsparkDrafter::kVerifyBlockSize + 1]{};

  void destroy_all() {
    for (int b = 0; b < MiniCpmoDsparkDrafter::kMaxBanks; ++b) {
      for (std::uint32_t r = 0u; r <= MiniCpmoDsparkDrafter::kVerifyBlockSize; ++r) {
        if (exec[b][r]) {
          cudaGraphExecDestroy(exec[b][r]);
          exec[b][r] = nullptr;
        }
        taps_ptr[b][r] = nullptr;
        failed[b][r] = false;
        warmup[b][r] = 0u;
      }
    }
  }
};
std::unordered_map<const MiniCpmoDsparkDrafter*, CtxAppendGraphState>& ctx_graph_map() {
  static std::unordered_map<const MiniCpmoDsparkDrafter*, CtxAppendGraphState> m;
  return m;
}
#endif

}  // namespace

MiniCpmoDsparkDrafter::~MiniCpmoDsparkDrafter() { release(); }

void MiniCpmoDsparkDrafter::release() {
#if GLITTER_HAS_CUDA
  for (int b = 0; b < kMaxBanks; ++b) {
    if (graph_exec_[b]) {
      cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph_exec_[b]));
      graph_exec_[b] = nullptr;
      graph_logits_ptr_[b] = nullptr;
    }
    graph_failed_[b] = false;
    warmup_runs_[b] = 0u;
  }
  if (h_pinned_) {
    cudaFreeHost(h_pinned_);
    h_pinned_ = nullptr;
  }
  if (d_scratch_slab_) {
    cudaFree(d_scratch_slab_);
    d_scratch_slab_ = nullptr;
  }
  if (d_kv_slab_) {
    cudaFree(d_kv_slab_);
    d_kv_slab_ = nullptr;
  }
  if (d_hot_slab_) {
    cudaFree(d_hot_slab_);
    d_hot_slab_ = nullptr;
  }
  has_hot_vocab_ = false;
  hot_vocab_size_ = 0u;
  d_hot_ids_ = nullptr;
  d_hot_lm_fp8_ = nullptr;
  d_hot_lm_scales_ = nullptr;
  d_hot_w2_fp8_ = nullptr;
  d_hot_w2_scales_ = nullptr;
  d_hot_w2_norms_ = nullptr;
  hot_lm_meta_map().erase(this);
  if (auto it = ctx_graph_map().find(this); it != ctx_graph_map().end()) {
    it->second.destroy_all();
    ctx_graph_map().erase(it);
  }
  if (d_weight_slab_) {
    cudaFree(d_weight_slab_);
    d_weight_slab_ = nullptr;
  }
#endif
  loaded_ = false;
  total_bytes_ = 0;
}

void MiniCpmoDsparkDrafter::reset_bank(int bank) noexcept {
  if (bank < 0 || bank >= num_banks_) return;
  bank_ctx_start_[bank] = 0u;
  bank_ctx_end_[bank] = 0u;
}

void MiniCpmoDsparkDrafter::rewind_bank(int bank, std::uint32_t new_ctx_len) noexcept {
  if (bank < 0 || bank >= num_banks_) return;
  if (new_ctx_len <= bank_ctx_start_[bank]) {
    bank_ctx_start_[bank] = 0u;
    bank_ctx_end_[bank] = 0u;
  } else if (new_ctx_len < bank_ctx_end_[bank]) {
    bank_ctx_end_[bank] = new_ctx_len;
  }
}

std::uint32_t MiniCpmoDsparkDrafter::choose_verify_k(const float conf[kVerifyBlockSize],
                                                     std::uint32_t max_k,
                                                     float cum_threshold,
                                                     std::uint32_t ctx_len) noexcept {
  const std::uint32_t cap = std::min(max_k, kVerifyBlockSize);
  if (cap <= 2u) return cap;
  (void)cum_threshold;
  // Wave D10: Calibrated to GB10's measured Wave D10 verify latency curve + `M > 8` m8->m16 cliff:
  //   E[accept(k)] = 1 + sum_{i=1}^{k-1} prod_{j=1}^i conf[j]
  //   cost(k)      = t_propose + t_fixed + t_cliff(k>8) + t_moe_pool * (1 - r^k)
  constexpr float kProposeMs = 1.42f;
  (void)ctx_len;
  constexpr float fixed_ms = 5.40f;
  constexpr float kCliffM16Ms = 2.20f;
  constexpr float kMoePoolMs = 17.50f;
  constexpr float kReuseDecay = 0.915f;
  static const float kConfPow = []() -> float {
    const char* e = std::getenv("GLITTER_MINICPMO_DSPARK_CONF_POW");
    if (e && *e) return std::strtof(e, nullptr);
    return 1.00f;
  }();
  float prod = 1.0f;
  float exp_acc = 1.0f;
  float decay_pow = kReuseDecay;  // r^1
  float best_tps = -1.0f;
  std::uint32_t best_k = 2u;
  for (std::uint32_t k = 2u; k <= cap; ++k) {
    const float c = std::clamp(conf[k - 1u], 0.0f, 1.0f);
    prod *= (kConfPow == 1.0f) ? c : std::pow(c, kConfPow);
    exp_acc += prod;
    decay_pow *= kReuseDecay;  // r^k
    const float cliff = (k > 8u) ? kCliffM16Ms : 0.0f;
    const float cost = kProposeMs + fixed_ms + cliff + kMoePoolMs * (1.0f - decay_pow);
    const float tps = exp_acc / cost;
    if (tps > best_tps) {
      best_tps = tps;
      best_k = k;
    }
  }
  return std::clamp(best_k, 2u, cap);
}

bool MiniCpmoDsparkDrafter::build_hot_vocab(const void* d_target_lm_head_w,
                                            const float* d_target_lm_head_row_scale,
                                            bool target_lm_head_is_fp8, std::uint32_t vocab_size,
                                            std::uint32_t hidden_size, void* stream,
                                            std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)d_target_lm_head_w;
  (void)d_target_lm_head_row_scale;
  (void)target_lm_head_is_fp8;
  (void)vocab_size;
  (void)hidden_size;
  (void)stream;
  (void)err_out;
  return true;
#else
  const char* full_env = std::getenv("GLITTER_MINICPMO_DSPARK_FULL_VOCAB");
  if ((full_env && std::strcmp(full_env, "1") == 0) || !loaded_ || d_target_lm_head_w == nullptr ||
      hidden_size != kHidden) {
    return true;
  }
  std::vector<std::uint32_t> hot_ids;
  if (!build_minicpmo_hot_vocab(vocab_size, hot_ids)) return true;
  if (const char* hv_env = std::getenv("GLITTER_MINICPMO_DSPARK_HOT_VOCAB"); hv_env && *hv_env) {
    const std::uint32_t cap_n = static_cast<std::uint32_t>(std::strtoul(hv_env, nullptr, 10));
    if (cap_n >= 4096u && cap_n < hot_ids.size()) {
      hot_ids.resize(cap_n & ~15u);
    }
  }
  const std::uint32_t hot_n = static_cast<std::uint32_t>(hot_ids.size());

  if (d_hot_slab_) {
    cudaFree(d_hot_slab_);
    d_hot_slab_ = nullptr;
  }
  for (int b = 0; b < kMaxBanks; ++b) {
    if (graph_exec_[b]) {
      cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph_exec_[b]));
      graph_exec_[b] = nullptr;
      graph_logits_ptr_[b] = nullptr;
    }
    graph_failed_[b] = false;
    warmup_runs_[b] = 0u;
  }

  const char* nvfp4_lm_env = std::getenv("GLITTER_MINICPMO_DSPARK_LM_NVFP4");
  const bool use_hot_nvfp4 = (nvfp4_lm_env && std::strcmp(nvfp4_lm_env, "1") == 0);

  std::size_t bytes = 0;
  bytes += align256(static_cast<std::size_t>(hot_n) * sizeof(std::uint32_t));  // hot_ids
  if (use_hot_nvfp4) {
    bytes += align256(static_cast<std::size_t>(hot_n) * (kHidden >> 1));       // hot_lm_q
    bytes += align256(static_cast<std::size_t>(hot_n) * (kHidden >> 4));       // hot_lm_s
    bytes += align256(sizeof(float));                                          // hot_lm_s2_dev
  } else {
    bytes += align256(static_cast<std::size_t>(hot_n) * kHidden);              // hot_lm_fp8
    bytes += align256(static_cast<std::size_t>(hot_n) * sizeof(float));        // hot_lm_scales
  }
  bytes += align256(static_cast<std::size_t>(hot_n) * kMarkovRank);            // hot_w2_fp8
  bytes += align256(static_cast<std::size_t>(hot_n) * sizeof(float));          // hot_w2_scales
  bytes += align256(static_cast<std::size_t>(hot_n) * sizeof(float));          // hot_w2_norms

  if (cudaMalloc(&d_hot_slab_, bytes) != cudaSuccess) {
    if (err_out) *err_out = "DSpark cudaMalloc hot-49K slab failed";
    return false;
  }
  auto* p = static_cast<std::uint8_t*>(d_hot_slab_);
  std::size_t off = 0;
  auto ah = [&](std::size_t n) -> void* {
    void* ptr = p + off;
    off += align256(n);
    return ptr;
  };
  d_hot_ids_ = static_cast<std::uint32_t*>(ah(static_cast<std::size_t>(hot_n) * 4u));
  std::uint8_t* d_hot_lm_s = nullptr;
  if (use_hot_nvfp4) {
    d_hot_lm_fp8_ = static_cast<std::uint8_t*>(ah(static_cast<std::size_t>(hot_n) * (kHidden >> 1)));
    d_hot_lm_s = static_cast<std::uint8_t*>(ah(static_cast<std::size_t>(hot_n) * (kHidden >> 4)));
    d_hot_lm_scales_ = static_cast<float*>(ah(sizeof(float)));
  } else {
    d_hot_lm_fp8_ = static_cast<std::uint8_t*>(ah(static_cast<std::size_t>(hot_n) * kHidden));
    d_hot_lm_scales_ = static_cast<float*>(ah(static_cast<std::size_t>(hot_n) * 4u));
  }
  d_hot_w2_fp8_ = static_cast<std::uint8_t*>(ah(static_cast<std::size_t>(hot_n) * kMarkovRank));
  d_hot_w2_scales_ = static_cast<float*>(ah(static_cast<std::size_t>(hot_n) * 4u));
  d_hot_w2_norms_ = static_cast<float*>(ah(static_cast<std::size_t>(hot_n) * 4u));

  auto s = static_cast<cudaStream_t>(stream);
  cudaMemcpyAsync(d_hot_ids_, hot_ids.data(), static_cast<std::size_t>(hot_n) * 4u,
                  cudaMemcpyHostToDevice, s);
  if (use_hot_nvfp4) {
    launch_dspark_gather_hot_lm_head_nvfp4(d_target_lm_head_w, d_target_lm_head_row_scale,
                                           target_lm_head_is_fp8, d_hot_ids_, hot_n, kHidden,
                                           d_hot_lm_fp8_, d_hot_lm_s, d_hot_lm_scales_, stream);
  } else {
    launch_dspark_gather_hot_lm_head_fp8(d_target_lm_head_w, d_target_lm_head_row_scale,
                                         target_lm_head_is_fp8, d_hot_ids_, hot_n, kHidden,
                                         d_hot_lm_fp8_, d_hot_lm_scales_, stream);
  }
  launch_dspark_gather_hot_markov_w2_fp8(d_markov_w2_, d_hot_ids_, hot_n, kMarkovRank,
                                         d_hot_w2_fp8_, d_hot_w2_scales_, d_hot_w2_norms_, stream);
  float h_s2 = 1.0f;
  if (use_hot_nvfp4) {
    cudaMemcpyAsync(&h_s2, d_hot_lm_scales_, sizeof(float), cudaMemcpyDeviceToHost, s);
  }
  cudaStreamSynchronize(s);
  hot_lm_meta_map()[this] = HotLmNvfp4Meta{use_hot_nvfp4, d_hot_lm_s, h_s2};

  hot_vocab_size_ = hot_n;
  has_hot_vocab_ = true;
  total_bytes_ += bytes;
  std::fprintf(stderr,
               "[glitter-minicpmo] DSpark-15 Hot-49K %s LM head + L2 FP8 Markov built "
               "(%u rows, %.1f MiB)\n",
               use_hot_nvfp4 ? "NVFP4" : "FP8", hot_n,
               static_cast<double>(bytes) / (1024.0 * 1024.0));
  return true;
#endif
}

bool MiniCpmoDsparkDrafter::load(const std::string& safetensors_path, int num_banks,
                                 std::uint32_t valid_vocab_size, void* stream,
                                 std::string* err_out) {
  release();
  num_banks_ = std::clamp(num_banks, 1, kMaxBanks);
  vocab_size_ = (valid_vocab_size > 0u) ? valid_vocab_size : kVocabSize;
  const char* bf16_env = std::getenv("GLITTER_MINICPMO_DSPARK_BF16");
  use_nvfp4_ = !(bf16_env && std::strcmp(bf16_env, "1") == 0);

#if !GLITTER_HAS_CUDA
  (void)safetensors_path;
  (void)stream;
  if (err_out) *err_out = "DSpark requires CUDA backend";
  return false;
#else
  std::size_t data_base = 0;
  std::unordered_map<std::string, SfEntry> sf;
  if (!parse_sf_header(safetensors_path, data_base, sf, err_out)) return false;

  std::ifstream file(safetensors_path, std::ios::binary);
  if (!file) {
    if (err_out) *err_out = "DSpark cannot reopen " + safetensors_path;
    return false;
  }

  auto read_host = [&](const std::string& key, std::vector<std::byte>& buf) -> bool {
    auto it = sf.find(key);
    if (it == sf.end()) {
      if (err_out) *err_out = "DSpark missing tensor: " + key;
      return false;
    }
    buf.resize(it->second.nbytes);
    file.seekg(static_cast<std::streamoff>(data_base + it->second.offset));
    file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return static_cast<bool>(file);
  };

  // Compute weight slab size
  auto lin_bytes = [&](std::uint32_t N, std::uint32_t K) -> std::size_t {
    if (!use_nvfp4_) return align256(static_cast<std::size_t>(N) * K * 2u);
    return align256(static_cast<std::size_t>(N) * (K / 2u)) +
           align256(static_cast<std::size_t>(N) * (K / 16u)) +
           align256(nvfp4_swz_scale_bytes(N, K));
  };

  std::size_t w_bytes = 0;
  w_bytes += lin_bytes(kHidden, kNumTaps * kHidden);              // fc
  w_bytes += lin_bytes(kNumLayers * 2u * kKvDim, kHidden);        // fused_ctx_kv
  w_bytes += align256(kHidden * 2u) * 2u;                         // hidden_norm + final_norm
  w_bytes += align256(static_cast<std::size_t>(vocab_size_) * kMarkovRank * 2u) * 2u; // w1 + w2
  w_bytes += align256(static_cast<std::size_t>(vocab_size_) * 4u); // w2_norms
  w_bytes += align256((kHidden + kMarkovRank) * 2u);              // conf_w
  w_bytes += align256(16u);                                       // conf_b
  for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
    w_bytes += align256(kHidden * 2u) * 2u;                       // input_norm + post_attn_norm
    w_bytes += align256(kHeadDim * 2u) * 2u;                      // q_norm + k_norm
    w_bytes += lin_bytes(kQDim + 2u * kKvDim, kHidden);           // fused qkv
    w_bytes += lin_bytes(kHidden, kQDim);                         // o
    w_bytes += lin_bytes(kInter, kHidden) * 2u;                   // gate + up
    w_bytes += lin_bytes(kHidden, kInter);                        // down
  }

  if (cudaMalloc(&d_weight_slab_, w_bytes) != cudaSuccess) {
    if (err_out) *err_out = "DSpark cudaMalloc weight slab failed";
    return false;
  }

  auto s = static_cast<cudaStream_t>(stream);
  // Temp staging GPU buffer for BF16 -> NVFP4 quantization (max matrix: fc = 2048*10240*2 = 40 MB)
  void* d_stage = nullptr;
  float* d_s2_tmp = nullptr;
  if (cudaMalloc(&d_stage, 64ull * 1024ull * 1024ull) != cudaSuccess ||
      cudaMalloc(&d_s2_tmp, 256u) != cudaSuccess) {
    if (d_stage) cudaFree(d_stage);
    if (d_s2_tmp) cudaFree(d_s2_tmp);
    release();
    if (err_out) *err_out = "DSpark cudaMalloc staging buffer failed";
    return false;
  }

  auto* base = static_cast<std::uint8_t*>(d_weight_slab_);
  std::size_t off = 0;
  auto alloc_w = [&](std::size_t bytes) -> void* {
    void* p = base + off;
    off += align256(bytes);
    return p;
  };

  auto upload_bf16 = [&](const std::string& key, void*& dst_ptr, std::size_t expected_bytes) -> bool {
    std::vector<std::byte> tmp;
    if (!read_host(key, tmp)) return false;
    dst_ptr = alloc_w(expected_bytes);
    const std::size_t copy_n = std::min(tmp.size(), expected_bytes);
    if (cudaMemcpyAsync(dst_ptr, tmp.data(), copy_n, cudaMemcpyHostToDevice, s) != cudaSuccess) {
      return false;
    }
    return true;
  };

  auto load_linear_from_host = [&](const std::byte* h_bf16, std::uint32_t N, std::uint32_t K,
                                   Nvfp4LinearView& view) -> bool {
    view.N = N;
    view.K = K;
    const std::size_t raw_bytes = static_cast<std::size_t>(N) * K * 2u;
    if (!use_nvfp4_) {
      void* p = alloc_w(raw_bytes);
      if (cudaMemcpyAsync(p, h_bf16, raw_bytes, cudaMemcpyHostToDevice, s) != cudaSuccess)
        return false;
      view.bf16 = p;
      return true;
    }
    if (cudaMemcpyAsync(d_stage, h_bf16, raw_bytes, cudaMemcpyHostToDevice, s) != cudaSuccess)
      return false;
    auto* q_ptr = static_cast<std::uint8_t*>(alloc_w(static_cast<std::size_t>(N) * (K / 2u)));
    auto* s_ptr = static_cast<std::uint8_t*>(alloc_w(static_cast<std::size_t>(N) * (K / 16u)));
    auto* swz_ptr = static_cast<std::uint8_t*>(alloc_w(nvfp4_swz_scale_bytes(N, K)));
    launch_dspark_quantize_nvfp4(d_stage, q_ptr, s_ptr, d_s2_tmp, N, K, stream);
    launch_swizzle_nvfp4_scales(s_ptr, swz_ptr, N, K, stream);
    float h_s2 = 1.0f;
    cudaMemcpyAsync(&h_s2, d_s2_tmp, sizeof(float), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    view.q = q_ptr;
    view.s = s_ptr;
    view.s_swz = swz_ptr;
    view.s2 = h_s2;
    return true;
  };

  auto load_linear = [&](const std::string& key, std::uint32_t N, std::uint32_t K,
                         Nvfp4LinearView& view) -> bool {
    std::vector<std::byte> tmp;
    if (!read_host(key, tmp)) return false;
    return load_linear_from_host(tmp.data(), N, K, view);
  };

  bool ok = true;
  ok = ok && load_linear("fc.weight", kHidden, kNumTaps * kHidden, fc_);
  ok = ok && upload_bf16("hidden_norm.weight", d_hidden_norm_, kHidden * 2u);
  ok = ok && upload_bf16("norm.weight", d_final_norm_, kHidden * 2u);
  ok = ok && upload_bf16("markov_head.markov_w1.weight", d_markov_w1_,
                         static_cast<std::size_t>(vocab_size_) * kMarkovRank * 2u);
  ok = ok && upload_bf16("markov_head.markov_w2.weight", d_markov_w2_,
                         static_cast<std::size_t>(vocab_size_) * kMarkovRank * 2u);
  if (ok) {
    d_markov_w2_norms_ =
        static_cast<float*>(alloc_w(static_cast<std::size_t>(vocab_size_) * sizeof(float)));
    launch_dspark_compute_w2_norms(d_markov_w2_, d_markov_w2_norms_, vocab_size_, kMarkovRank,
                                   stream);
  }
  if (ok && sf.count("confidence_head.proj.weight")) {
    ok = ok && upload_bf16("confidence_head.proj.weight", d_conf_w_, (kHidden + kMarkovRank) * 2u);
    if (sf.count("confidence_head.proj.bias")) {
      ok = ok && upload_bf16("confidence_head.proj.bias", d_conf_b_, 2u);
    }
  }

  std::vector<std::byte> ctx_kv_concat(
      static_cast<std::size_t>(kNumLayers) * 2u * kKvDim * kHidden * 2u);
  for (std::uint32_t l = 0u; ok && l < kNumLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    auto& lw = layers_[l];
    ok = ok && upload_bf16(p + "input_layernorm.weight", lw.input_norm, kHidden * 2u);
    ok = ok && upload_bf16(p + "post_attention_layernorm.weight", lw.post_attn_norm, kHidden * 2u);
    ok = ok && upload_bf16(p + "self_attn.q_norm.weight", lw.q_norm, kHeadDim * 2u);
    ok = ok && upload_bf16(p + "self_attn.k_norm.weight", lw.k_norm, kHeadDim * 2u);

    std::vector<std::byte> q_h, k_h, v_h;
    ok = ok && read_host(p + "self_attn.q_proj.weight", q_h);
    ok = ok && read_host(p + "self_attn.k_proj.weight", k_h);
    ok = ok && read_host(p + "self_attn.v_proj.weight", v_h);
    if (ok) {
      std::vector<std::byte> qkv_h;
      qkv_h.reserve(q_h.size() + k_h.size() + v_h.size());
      qkv_h.insert(qkv_h.end(), q_h.begin(), q_h.end());
      qkv_h.insert(qkv_h.end(), k_h.begin(), k_h.end());
      qkv_h.insert(qkv_h.end(), v_h.begin(), v_h.end());
      ok = load_linear_from_host(qkv_h.data(), kQDim + 2u * kKvDim, kHidden, lw.qkv);

      const std::size_t kv_bytes = static_cast<std::size_t>(kKvDim) * kHidden * 2u;
      std::memcpy(ctx_kv_concat.data() + static_cast<std::size_t>(l) * 2u * kv_bytes, k_h.data(),
                  kv_bytes);
      std::memcpy(ctx_kv_concat.data() + (static_cast<std::size_t>(l) * 2u + 1u) * kv_bytes,
                  v_h.data(), kv_bytes);
    }
    ok = ok && load_linear(p + "self_attn.o_proj.weight", kHidden, kQDim, lw.o);
    ok = ok && load_linear(p + "mlp.gate_proj.weight", kInter, kHidden, lw.gate);
    ok = ok && load_linear(p + "mlp.up_proj.weight", kInter, kHidden, lw.up);
    ok = ok && load_linear(p + "mlp.down_proj.weight", kHidden, kInter, lw.down);
  }
  if (ok) {
    ok = load_linear_from_host(ctx_kv_concat.data(), kNumLayers * 2u * kKvDim, kHidden,
                               fused_ctx_kv_);
  }

  cudaStreamSynchronize(s);
  cudaFree(d_stage);
  cudaFree(d_s2_tmp);
  if (!ok) {
    release();
    return false;
  }

  // Allocate per-bank ring KV cache: [num_banks][5][2][2048, 512] BF16 (~20 MB/bank)
  const std::size_t single_kv_bytes = align256(static_cast<std::size_t>(kRingCap) * kKvDim * 2u);
  const std::size_t kv_total =
      static_cast<std::size_t>(num_banks_) * kNumLayers * 2u * single_kv_bytes;
  if (cudaMalloc(&d_kv_slab_, kv_total) != cudaSuccess) {
    release();
    if (err_out) *err_out = "DSpark cudaMalloc ring KV failed";
    return false;
  }
  auto* kv_ptr = static_cast<std::uint8_t*>(d_kv_slab_);
  std::size_t kv_off = 0;
  for (int b = 0; b < num_banks_; ++b) {
    for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
      d_k_ring_[b][l] = kv_ptr + kv_off;
      kv_off += single_kv_bytes;
      d_v_ring_[b][l] = kv_ptr + kv_off;
      kv_off += single_kv_bytes;
    }
    bank_ctx_start_[b] = 0u;
    bank_ctx_end_[b] = 0u;
  }

  // Allocate scratch slab (ctx_chunk <= 256 rows + 15-row propose buffers)
  constexpr std::uint32_t kCtxChunk = 256u;
  std::size_t sc_bytes = 0;
  sc_bytes += align256(static_cast<std::size_t>(kCtxChunk) * kHidden * 2u);           // ctx_hidden
  sc_bytes += align256(static_cast<std::size_t>(kCtxChunk) * kNumLayers * 2u * kKvDim * 2u); // ctx_kv
  sc_bytes += align256(static_cast<std::size_t>(kBlockSize) * kHidden * 2u) * 4u;     // stream, norm, attn_out, acc
  sc_bytes += align256(static_cast<std::size_t>(kBlockSize) * (kQDim + 2u * kKvDim) * 2u); // qkv
  sc_bytes += align256(static_cast<std::size_t>(kBlockSize) * kQDim * 2u);            // q
  sc_bytes += align256(static_cast<std::size_t>(kBlockSize) * kKvDim * 2u) * 2u;      // k, v
  sc_bytes += align256(static_cast<std::size_t>(kBlockSize) * kNumQHeads * 24u * 258u * 4u); // attn_partials
  sc_bytes += align256(static_cast<std::size_t>(kBlockSize) * kInter * 2u) * 3u;      // gate, up, act
  sc_bytes += align256(8192u);                                                        // markov scratch
  sc_bytes += align256(static_cast<std::size_t>(kCtxChunk) * (kNumTaps * kHidden / 2u)); // quant fp4
  sc_bytes += align256(nvfp4_swz_scale_bytes(kCtxChunk, kNumTaps * kHidden));         // quant sf
  sc_bytes += align256(sizeof(DsparkStepHeader));
  sc_bytes += align256(kVerifyBlockSize * sizeof(std::uint32_t));
  sc_bytes += align256(kVerifyBlockSize * sizeof(float));

  if (cudaMalloc(&d_scratch_slab_, sc_bytes) != cudaSuccess ||
      cudaMallocHost(&h_pinned_, sizeof(DsparkHostPinned)) != cudaSuccess) {
    release();
    if (err_out) *err_out = "DSpark cudaMalloc scratch/pinned failed";
    return false;
  }

  auto* sp = static_cast<std::uint8_t*>(d_scratch_slab_);
  std::size_t so = 0;
  auto alloc_s = [&](std::size_t n) -> void* {
    void* p = sp + so;
    so += align256(n);
    return p;
  };

  d_ctx_hidden_ = alloc_s(static_cast<std::size_t>(kCtxChunk) * kHidden * 2u);
  d_ctx_kv_ = alloc_s(static_cast<std::size_t>(kCtxChunk) * kNumLayers * 2u * kKvDim * 2u);
  d_stream_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kHidden * 2u);
  d_norm_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kHidden * 2u);
  d_attn_out_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kHidden * 2u);
  d_acc_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kHidden * 2u);
  d_qkv_ = alloc_s(static_cast<std::size_t>(kBlockSize) * (kQDim + 2u * kKvDim) * 2u);
  d_q_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kQDim * 2u);
  d_k_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kKvDim * 2u);
  d_v_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kKvDim * 2u);
  d_attn_partials_ =
      static_cast<float*>(alloc_s(static_cast<std::size_t>(kBlockSize) * kNumQHeads * 24u * 258u * 4u));
  d_mlp_gate_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kInter * 2u);
  d_mlp_up_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kInter * 2u);
  d_mlp_act_ = alloc_s(static_cast<std::size_t>(kBlockSize) * kInter * 2u);
  d_markov_scratch_ = alloc_s(8192u);
  d_quant_fp4_ =
      static_cast<std::uint8_t*>(alloc_s(static_cast<std::size_t>(kCtxChunk) * (kNumTaps * kHidden / 2u)));
  d_quant_sf_ =
      static_cast<std::uint8_t*>(alloc_s(nvfp4_swz_scale_bytes(kCtxChunk, kNumTaps * kHidden)));
  d_step_hdr_ = static_cast<std::uint32_t*>(alloc_s(sizeof(DsparkStepHeader)));
  d_block_toks_ = d_step_hdr_;
  d_block_pos_ = d_step_hdr_ + kBlockSize;
  d_ctx_ring_info_ = d_block_pos_ + kBlockSize;
  d_anchor_ = d_ctx_ring_info_ + 2u;
  d_draft_toks_ = static_cast<std::uint32_t*>(alloc_s(kVerifyBlockSize * sizeof(std::uint32_t)));
  d_draft_conf_ = static_cast<float*>(alloc_s(kVerifyBlockSize * sizeof(float)));
  // Zero d_markov_scratch_ (includes tail slots +7680 d_ctx_pos0 and +7684 d_splitk_done_cnt!)
  cudaMemsetAsync(d_markov_scratch_, 0, 8192u, s);
  cudaStreamSynchronize(s);

  total_bytes_ = w_bytes + kv_total + sc_bytes;
  loaded_ = true;
  std::fprintf(stderr,
               "[glitter-minicpmo] DSpark-15 loaded (%s body, %.1f MiB total, %d KV banks)\n",
               use_nvfp4_ ? "NVFP4" : "BF16",
               static_cast<double>(total_bytes_) / (1024.0 * 1024.0), num_banks_);
  return true;
#endif
}

bool MiniCpmoDsparkDrafter::append_context(int bank, const void* d_taps_5h, std::uint32_t n_rows,
                                           std::uint32_t pos0, void* stream,
                                           std::string* err_out) {
  if (!loaded_ || n_rows == 0u) return true;
  if (bank < 0 || bank >= num_banks_) {
    if (err_out) *err_out = "DSpark invalid bank";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)d_taps_5h;
  (void)pos0;
  (void)stream;
  return false;
#else
  DsparkCtxLayerPtrs ptrs{};
  for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
    ptrs.k_norm[l] = layers_[l].k_norm;
    ptrs.k_ring[l] = d_k_ring_[bank][l];
    ptrs.v_ring[l] = d_v_ring_[bank][l];
  }

  constexpr std::uint32_t kCtxChunk = 256u;
  const auto* src = static_cast<const std::uint8_t*>(d_taps_5h);
  const std::size_t row_bytes = static_cast<std::size_t>(kNumTaps) * kHidden * 2u;
  auto* d_ctx_pos0 = reinterpret_cast<std::uint32_t*>(
      static_cast<std::uint8_t*>(d_markov_scratch_) + 7680u);
  auto* d_done_cnt = reinterpret_cast<std::uint32_t*>(
      static_cast<std::uint8_t*>(d_markov_scratch_) + 7684u);

  static const bool allow_graphs = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_CUDA_GRAPHS");
    return !(e && std::strcmp(e, "0") == 0);
  }();

  if (n_rows <= kVerifyBlockSize) {
    auto s = static_cast<cudaStream_t>(stream);
    auto* hp = static_cast<DsparkHostPinned*>(h_pinned_);
    hp->ctx_pos0 = pos0;
    cudaMemcpyAsync(d_ctx_pos0, &hp->ctx_pos0, sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);

    auto emit_ctx = [&]() {
      if (use_nvfp4_) {
        launch_dspark_linear_plain_norm_decode(src, fc_, d_attn_partials_, nullptr, d_hidden_norm_,
                                               d_ctx_hidden_, d_done_cnt, n_rows, kRmsEps, stream);
      } else {
        launch_dense_linear(src, nullptr, nullptr, 1.0f, fc_, d_ctx_hidden_, n_rows, d_quant_fp4_,
                            d_quant_sf_, stream);
        launch_rms_norm_plain_bf16(d_ctx_hidden_, d_hidden_norm_, d_ctx_hidden_, n_rows, kHidden,
                                   kRmsEps, stream);
      }
      launch_dense_linear(d_ctx_hidden_, nullptr, nullptr, 1.0f, fused_ctx_kv_, d_ctx_kv_, n_rows,
                          d_quant_fp4_, d_quant_sf_, stream);
      launch_dspark_ctx_kv_scatter(d_ctx_kv_, ptrs, n_rows, 0u, kRingCap, kNumKvHeads, kHeadDim,
                                   kRopeTheta, kRmsEps, stream, d_ctx_pos0);
    };

    auto& cg = ctx_graph_map()[this];
    if (allow_graphs && !cg.failed[bank][n_rows]) {
      if (cg.exec[bank][n_rows] && cg.taps_ptr[bank][n_rows] == d_taps_5h) {
        if (cudaGraphLaunch(cg.exec[bank][n_rows], s) != cudaSuccess) {
          (void)cudaGetLastError();
          cg.failed[bank][n_rows] = true;
          emit_ctx();
        }
      } else if (cg.warmup[bank][n_rows] < 1u) {
        ++cg.warmup[bank][n_rows];
        emit_ctx();
      } else {
        if (cg.exec[bank][n_rows]) {
          cudaGraphExecDestroy(cg.exec[bank][n_rows]);
          cg.exec[bank][n_rows] = nullptr;
        }
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
          emit_ctx();
          if (cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
              cg.exec[bank][n_rows] = exec;
              cg.taps_ptr[bank][n_rows] = d_taps_5h;
              cudaGraphDestroy(graph);
              cudaGraphLaunch(exec, s);
            } else {
              cudaGraphDestroy(graph);
              cg.failed[bank][n_rows] = true;
              emit_ctx();
            }
          } else {
            (void)cudaGetLastError();
            cg.failed[bank][n_rows] = true;
            emit_ctx();
          }
        } else {
          (void)cudaGetLastError();
          cg.failed[bank][n_rows] = true;
          emit_ctx();
        }
      }
    } else {
      emit_ctx();
    }
  } else {
    std::uint32_t done = 0u;
    while (done < n_rows) {
      const std::uint32_t chunk = std::min(kCtxChunk, n_rows - done);
      const void* chunk_in = src + static_cast<std::size_t>(done) * row_bytes;

      launch_dense_linear(chunk_in, nullptr, nullptr, 1.0f, fc_, d_ctx_hidden_, chunk, d_quant_fp4_,
                          d_quant_sf_, stream);
      launch_rms_norm_plain_bf16(d_ctx_hidden_, d_hidden_norm_, d_ctx_hidden_, chunk, kHidden,
                                 kRmsEps, stream);
      launch_dense_linear(d_ctx_hidden_, nullptr, nullptr, 1.0f, fused_ctx_kv_, d_ctx_kv_, chunk,
                          d_quant_fp4_, d_quant_sf_, stream);
      launch_dspark_ctx_kv_scatter(d_ctx_kv_, ptrs, chunk, pos0 + done, kRingCap, kNumKvHeads,
                                   kHeadDim, kRopeTheta, kRmsEps, stream);
      done += chunk;
    }
  }

  const std::uint32_t new_end = pos0 + n_rows;
  if (bank_ctx_end_[bank] == 0u || pos0 < bank_ctx_start_[bank] || pos0 > bank_ctx_end_[bank]) {
    bank_ctx_start_[bank] = (new_end > kRingCap) ? (new_end - kRingCap) : pos0;
  }
  bank_ctx_end_[bank] = new_end;
  if (bank_ctx_end_[bank] - bank_ctx_start_[bank] > kRingCap) {
    bank_ctx_start_[bank] = bank_ctx_end_[bank] - kRingCap;
  }
  return true;
#endif
}

bool MiniCpmoDsparkDrafter::propose(int bank, std::uint32_t anchor_token, std::uint32_t position,
                                    const void* d_target_embed, const void* d_lm_head_w,
                                    const float* d_lm_head_row_scale, bool lm_head_is_fp8,
                                    const Q2LmHeadView* q2_lm_head, void* d_shared_logits,
                                    std::uint32_t out_block[kVerifyBlockSize],
                                    float out_conf[kVerifyBlockSize], void* stream,
                                    std::string* err_out) {
  if (!loaded_ || bank < 0 || bank >= num_banks_) {
    if (err_out) *err_out = "DSpark not loaded or invalid bank";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)anchor_token;
  (void)position;
  (void)d_target_embed;
  (void)d_lm_head_w;
  (void)d_lm_head_row_scale;
  (void)lm_head_is_fp8;
  (void)q2_lm_head;
  (void)d_shared_logits;
  (void)out_block;
  (void)out_conf;
  (void)stream;
  return false;
#else
  auto s = static_cast<cudaStream_t>(stream);
  auto* hp = static_cast<DsparkHostPinned*>(h_pinned_);

  if (anchor_token >= vocab_size_) anchor_token = 0u;
  hp->hdr.block_toks[0] = anchor_token;
  hp->hdr.block_pos[0] = position;
  for (std::uint32_t i = 1u; i < kBlockSize; ++i) {
    hp->hdr.block_toks[i] = kMaskTokenId;
    hp->hdr.block_pos[i] = position + i;
  }
  const std::uint32_t ctx_len = bank_ctx_end_[bank] - bank_ctx_start_[bank];
  hp->hdr.ctx_ring_info[0] = bank_ctx_start_[bank];
  hp->hdr.ctx_ring_info[1] = std::min(ctx_len, kRingCap);
  hp->hdr.anchor = anchor_token;

  cudaMemcpyAsync(d_step_hdr_, &hp->hdr, sizeof(DsparkStepHeader), cudaMemcpyHostToDevice, s);

  auto emit_body = [&]() {
    static const bool prof = []() {
      const char* e = std::getenv("GLITTER_MINICPMO_PROFILE");
      return (e && std::strcmp(e, "1") == 0);
    }();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool do_prof =
        prof && (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
        (cap_st == cudaStreamCaptureStatusNone);
    cudaEvent_t de0 = nullptr, de1 = nullptr, de2 = nullptr, de3 = nullptr;
    if (do_prof) {
      cudaEventCreate(&de0);
      cudaEventCreate(&de1);
      cudaEventCreate(&de2);
      cudaEventCreate(&de3);
      cudaEventRecord(de0, s);
    }

    launch_embed_gather(d_block_toks_, d_target_embed, d_stream_, kBlockSize, kHidden, vocab_size_,
                        stream);
    launch_rms_norm_plain_bf16(d_stream_, layers_[0].input_norm, d_norm_, kBlockSize, kHidden,
                               kRmsEps, stream);

    auto* d_done_cnt = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(d_markov_scratch_) + 7684u);
    for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
      const auto& lw = layers_[l];
      launch_dense_linear(d_norm_, nullptr, nullptr, 1.0f, lw.qkv, d_qkv_, kBlockSize, d_quant_fp4_,
                          d_quant_sf_, stream);
      launch_dspark_qkv_norm_rope(d_qkv_, lw.q_norm, lw.k_norm, d_block_pos_, d_q_, d_k_, d_v_,
                                  kBlockSize, kNumQHeads, kNumKvHeads, kHeadDim, kRopeTheta,
                                  kRmsEps, stream);
      launch_dspark_bidir_attn_d256(d_q_, d_k_ring_[bank][l], d_v_ring_[bank][l], d_k_, d_v_,
                                    d_attn_partials_, d_attn_out_, d_ctx_ring_info_, kBlockSize,
                                    kNumQHeads, kNumKvHeads, kHeadDim, kRingCap, stream);
      if (use_nvfp4_) {
        launch_dspark_linear_plain_norm_decode(d_attn_out_, lw.o, d_attn_partials_, d_stream_,
                                               lw.post_attn_norm, d_norm_, d_done_cnt, kBlockSize,
                                               kRmsEps, stream);
        launch_nvfp4_swiglu_decode(d_norm_, lw.gate, lw.up, d_mlp_act_, kBlockSize, stream);
        const void* next_norm_w = (l + 1u < kNumLayers) ? layers_[l + 1u].input_norm : d_final_norm_;
        launch_dspark_linear_plain_norm_decode(d_mlp_act_, lw.down, d_attn_partials_, d_stream_,
                                               next_norm_w, d_norm_, d_done_cnt, kBlockSize,
                                               kRmsEps, stream);
      } else {
        launch_dense_linear(d_attn_out_, nullptr, nullptr, 1.0f, lw.o, d_acc_, kBlockSize,
                            d_quant_fp4_, d_quant_sf_, stream);
        launch_bf16_residual_add_rms_norm_plain(d_stream_, d_acc_, lw.post_attn_norm, d_norm_,
                                                kBlockSize, kHidden, kRmsEps, stream);
        launch_bf16_linear(d_norm_, lw.gate.bf16, d_mlp_gate_, kBlockSize, kInter, kHidden, stream);
        launch_bf16_linear(d_norm_, lw.up.bf16, d_mlp_up_, kBlockSize, kInter, kHidden, stream);
        launch_swiglu_bf16(d_mlp_gate_, d_mlp_up_, d_mlp_act_, kBlockSize * kInter, stream);
        launch_dense_linear(d_mlp_act_, nullptr, nullptr, 1.0f, lw.down, d_acc_, kBlockSize,
                            d_quant_fp4_, d_quant_sf_, stream);
        const void* next_norm_w = (l + 1u < kNumLayers) ? layers_[l + 1u].input_norm : d_final_norm_;
        launch_bf16_residual_add_rms_norm_plain(d_stream_, d_acc_, next_norm_w, d_norm_, kBlockSize,
                                                kHidden, kRmsEps, stream);
      }
    }
    if (do_prof) cudaEventRecord(de1, s);

    static const bool dspark_use_q2 = []() {
      const char* e = std::getenv("GLITTER_MINICPMO_DSPARK_Q2");
      return (e && std::strcmp(e, "1") == 0);
    }();
    const bool use_hot = has_hot_vocab_ && !dspark_use_q2;
    const std::uint32_t logit_cols = use_hot ? hot_vocab_size_ : vocab_size_;
    if (use_hot) {
      const auto& meta = hot_lm_meta_map()[this];
      if (meta.is_nvfp4 && meta.scales != nullptr) {
        Nvfp4LinearView hot_lm{};
        hot_lm.q = d_hot_lm_fp8_;
        hot_lm.s = meta.scales;
        hot_lm.s2 = meta.s2;
        hot_lm.N = hot_vocab_size_;
        hot_lm.K = kHidden;
        launch_dense_linear(d_norm_, nullptr, nullptr, 1.0f, hot_lm, d_shared_logits, kBlockSize,
                            nullptr, nullptr, stream);
      } else {
        launch_fp8_linear(d_norm_, d_hot_lm_fp8_, d_hot_lm_scales_, d_shared_logits, kBlockSize,
                          hot_vocab_size_, kHidden, stream);
      }
    } else if (dspark_use_q2 && q2_lm_head && q2_lm_head->codes && q2_lm_head->scales_h2) {
      launch_lm_head_q2_exact(d_norm_, q2_lm_head->codes, q2_lm_head->scales_h2, d_lm_head_w,
                              d_lm_head_row_scale, lm_head_is_fp8, d_shared_logits,
                              q2_lm_head->row_max, q2_lm_head->cand_count, q2_lm_head->cand_ids,
                              kBlockSize, vocab_size_, kHidden, vocab_size_, stream);
    } else if (lm_head_is_fp8) {
      launch_fp8_linear(d_norm_, static_cast<const std::uint8_t*>(d_lm_head_w),
                        d_lm_head_row_scale, d_shared_logits, kBlockSize, vocab_size_, kHidden,
                        stream);
    } else {
      launch_bf16_linear(d_norm_, d_lm_head_w, d_shared_logits, kBlockSize, vocab_size_, kHidden,
                         stream);
    }
    if (do_prof) cudaEventRecord(de2, s);

    launch_dspark_markov_conf_step(
        d_shared_logits, d_norm_, d_markov_w1_, d_markov_w2_,
        use_hot ? d_hot_w2_fp8_ : nullptr, use_hot ? d_hot_w2_scales_ : nullptr,
        use_hot ? d_hot_w2_norms_ : d_markov_w2_norms_, use_hot ? d_hot_ids_ : nullptr, d_conf_w_,
        d_conf_b_, d_anchor_, d_draft_toks_, d_draft_conf_, d_markov_scratch_, kBlockSize,
        logit_cols, kHidden, kMarkovRank, stream);
    if (do_prof) {
      cudaEventRecord(de3, s);
      cudaEventSynchronize(de3);
      float m_body = 0, m_lm = 0, m_mkv = 0;
      cudaEventElapsedTime(&m_body, de0, de1);
      cudaEventElapsedTime(&m_lm, de1, de2);
      cudaEventElapsedTime(&m_mkv, de2, de3);
      cudaEventDestroy(de0);
      cudaEventDestroy(de1);
      cudaEventDestroy(de2);
      cudaEventDestroy(de3);
      static int dpcnt = 0;
      if (++dpcnt <= 4) {
        std::fprintf(stderr, "[PROF DSPARK] total=%.2f ms | body5L=%.2f lm_head=%.2f markov14=%.2f\n",
                     m_body + m_lm + m_mkv, m_body, m_lm, m_mkv);
      }
    }
  };

  static const bool allow_graphs = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_CUDA_GRAPHS");
    return !(e && std::strcmp(e, "0") == 0);
  }();

  if (allow_graphs && !graph_failed_[bank]) {
    if (graph_exec_[bank] && graph_logits_ptr_[bank] == d_shared_logits) {
      if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph_exec_[bank]), s) != cudaSuccess) {
        (void)cudaGetLastError();
        graph_failed_[bank] = true;
        emit_body();
      }
    } else if (warmup_runs_[bank] < 1u) {
      ++warmup_runs_[bank];
      emit_body();
    } else {
      if (graph_exec_[bank]) {
        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph_exec_[bank]));
        graph_exec_[bank] = nullptr;
      }
      cudaGraph_t graph = nullptr;
      if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_body();
        if (cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr) {
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
            graph_exec_[bank] = exec;
            graph_logits_ptr_[bank] = d_shared_logits;
            cudaGraphDestroy(graph);
            cudaGraphLaunch(exec, s);
          } else {
            cudaGraphDestroy(graph);
            graph_failed_[bank] = true;
            emit_body();
          }
        } else {
          (void)cudaGetLastError();
          graph_failed_[bank] = true;
          emit_body();
        }
      } else {
        (void)cudaGetLastError();
        graph_failed_[bank] = true;
        emit_body();
      }
    }
  } else {
    emit_body();
  }

  cudaMemcpyAsync(hp->draft_toks, d_draft_toks_, kVerifyBlockSize * sizeof(std::uint32_t),
                  cudaMemcpyDeviceToHost, s);
  cudaMemcpyAsync(hp->draft_conf, d_draft_conf_, kVerifyBlockSize * sizeof(float),
                  cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);

  std::memcpy(out_block, hp->draft_toks, kVerifyBlockSize * sizeof(std::uint32_t));
  std::memcpy(out_conf, hp->draft_conf, kVerifyBlockSize * sizeof(float));
  return true;
#endif
}

}  // namespace glitter::minicpmo
