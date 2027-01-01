// SPDX-License-Identifier: Apache-2.0
#include "minicpmo.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <utility>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter::minicpmo {
namespace {

#if GLITTER_HAS_CUDA
inline std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t(255u); }
#endif

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Parse lightweight int/bool/string fields out of `.glit` JSON metadata.
bool meta_get_u32(std::string_view j, std::string_view key, std::uint32_t& out) {
  std::string pat = "\"" + std::string(key) + "\"";
  const auto p = j.find(pat);
  if (p == std::string_view::npos) return false;
  auto c = j.find(':', p + pat.size());
  if (c == std::string_view::npos) return false;
  ++c;
  while (c < j.size() && (j[c] == ' ' || j[c] == '\t')) ++c;
  if (c >= j.size() || j[c] < '0' || j[c] > '9') return false;
  std::uint32_t v = 0;
  while (c < j.size() && j[c] >= '0' && j[c] <= '9') v = v * 10u + static_cast<std::uint32_t>(j[c++] - '0');
  out = v;
  return true;
}

bool meta_get_float(std::string_view j, std::string_view key, float& out) {
  std::string pat = "\"" + std::string(key) + "\"";
  const auto p = j.find(pat);
  if (p == std::string_view::npos) return false;
  auto c = j.find(':', p + pat.size());
  if (c == std::string_view::npos) return false;
  ++c;
  while (c < j.size() && (j[c] == ' ' || j[c] == '\t')) ++c;
  char* ep = nullptr;
  std::string tmp(j.substr(c, std::min<std::size_t>(32, j.size() - c)));
  float v = std::strtof(tmp.c_str(), &ep);
  if (ep == tmp.c_str()) return false;
  out = v;
  return true;
}

bool meta_get_str(std::string_view j, std::string_view key, std::string& out) {
  std::string pat = "\"" + std::string(key) + "\"";
  const auto p = j.find(pat);
  if (p == std::string_view::npos) return false;
  auto c = j.find(':', p + pat.size());
  if (c == std::string_view::npos) return false;
  auto q0 = j.find('"', c + 1);
  if (q0 == std::string_view::npos) return false;
  auto q1 = j.find('"', q0 + 1);
  if (q1 == std::string_view::npos) return false;
  out.assign(j.substr(q0 + 1, q1 - (q0 + 1)));
  return true;
}

const void* resolve_tensor(const GlitFile& gf, const std::byte* slab, const std::string& name,
                           std::string* err_out, float* scale_out = nullptr) {
  const auto* td = gf.find(name);
  if (!td) {
    if (err_out) *err_out = "MiniCPM-o .glit missing tensor: " + name;
    return nullptr;
  }
  if (scale_out) *scale_out = td->tensor_scale;
  return slab + td->rel_offset;
}

const void* resolve_tensor_opt(const GlitFile& gf, const std::byte* slab, const std::string& name) {
  const auto* td = gf.find(name);
  return td ? (slab + td->rel_offset) : nullptr;
}

#if GLITTER_HAS_CUDA
// Optimal global scale factor `inv_g = 32.0f` for SM121 NVFP4 W4A4 MoE activations:
// increases UE4M3 precision on post-RMSNorm activations while preserving lossless headroom.
constexpr float kW4A4ActInvG = 32.0f;
constexpr float kW4A4ActG = 1.0f / kW4A4ActInvG;

inline bool allow_inline_near_end() noexcept {
  static const bool v = []() -> bool {
    const char* ei = std::getenv("GLITTER_MINICPMO_INLINE_NEAR_END");
    if (ei && std::strcmp(ei, "0") == 0) return false;
    const char* eq = std::getenv("GLITTER_MINICPMO_GDN_QKVZ_I8");
    if (eq && (std::strcmp(eq, "1") == 0 || std::strcmp(eq, "2") == 0)) return false;
    return true;
  }();
  return v;
}
#endif

#if GLITTER_HAS_CUDA
struct HostPinnedStepIo {
  std::uint32_t tok_ids[MiniCpmoEngine::kMaxVerifyK];
  std::uint32_t step_pos[2u * MiniCpmoEngine::kMaxBanks];
  std::uint32_t fuse_commit;
  std::uint32_t suppress_tok[MiniCpmoEngine::kMaxBanks];
  TopKEntry topk[MiniCpmoEngine::kMaxVerifyK * MiniCpmoEngine::kTopKCap];
  ExactLogprobRow lp_rows[32];
  std::uint32_t lp_targets[32];
};
#endif

#if GLITTER_HAS_CUDA
std::vector<std::uint32_t> augment_prefix_checkpoints(const std::vector<std::uint32_t>* base_ckpts,
                                                      std::uint32_t total,
                                                      bool skip_checkpoints,
                                                      bool inline_near_end) {
  std::vector<std::uint32_t> out;
  if (skip_checkpoints || total < 2u) return out;
  if (base_ckpts) {
    for (std::uint32_t cl : *base_ckpts) {
      if (cl > 0u && cl < total) out.push_back(cl);
    }
  }
  if (!inline_near_end && total >= 512u) {
    const std::uint32_t near_end = (total - 32u) & ~255u;
    if (near_end >= 256u && near_end < total - 1u) {
      bool covered = false;
      for (std::uint32_t cl : out) {
        if (cl + 256u >= near_end && cl < total - 1u) {
          covered = true;
          break;
        }
      }
      if (!covered) out.push_back(near_end);
    }
  }
  if (total >= 64u) {
    out.push_back(total - 1u);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::uint32_t get_copy_min_k() noexcept {
  static const std::uint32_t k = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_COPY_MIN_K");
    if (e && *e) return std::max<std::uint32_t>(2u, static_cast<std::uint32_t>(std::atoi(e)));
    return 4u;
  }();
  return k;
}
#endif

bool check_and_trim_stop_sequence(std::string& raw_output, std::size_t prev_len,
                                  const std::vector<std::string>& stop_seqs,
                                  std::string& piece_to_emit) {
  if (stop_seqs.empty()) return false;
  std::size_t best_pos = std::string::npos;
  for (const auto& s : stop_seqs) {
    if (s.empty()) continue;
    const std::size_t search_from = (prev_len > s.size()) ? (prev_len - s.size()) : 0u;
    const std::size_t pos = raw_output.find(s, search_from);
    if (pos != std::string::npos && pos < best_pos) best_pos = pos;
  }
  if (best_pos == std::string::npos) return false;
  raw_output.resize(best_pos);
  if (best_pos <= prev_len) {
    piece_to_emit.clear();
  } else {
    const std::size_t keep = best_pos - prev_len;
    if (keep < piece_to_emit.size()) piece_to_emit.resize(keep);
  }
  return true;
}

}  // namespace

MiniCpmoEngine::ActiveGenState::~ActiveGenState() {
#if GLITTER_HAS_CUDA
  if (d_mm_feats) {
    cudaFree(d_mm_feats);
    d_mm_feats = nullptr;
  }
#endif
}

MiniCpmoEngine::~MiniCpmoEngine() { unload(); }

void MiniCpmoEngine::unload() noexcept {
  prefill_mxfp8_ = false;
  dspark_.release();
  audio_.release();
  vision_.release();
  tts_.release();
#if GLITTER_HAS_CUDA
  for (int b = 0; b < kMaxBanks; ++b) {
    auto& bk = banks_[b];
    for (std::uint32_t k = 0; k <= kMaxVerifyK; ++k) {
      if (bk.decode_graphs[k]) {
        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(bk.decode_graphs[k]));
        bk.decode_graphs[k] = nullptr;
      }
      bk.decode_graph_failed[k] = false;
      bk.decode_warmup[k] = 0u;
    }
    for (auto& ck : bk.checkpoints) {
      if (ck.d_gdn_snapshot) {
        cudaFree(ck.d_gdn_snapshot);
        ck.d_gdn_snapshot = nullptr;
      }
    }
    bk.checkpoints.clear();
    if (bk.d_stage_slab) {
      cudaFree(bk.d_stage_slab);
      bk.d_stage_slab = nullptr;
    }
    if (bk.d_gdn_slab) {
      cudaFree(bk.d_gdn_slab);
      bk.d_gdn_slab = nullptr;
    }
    if (bk.d_kv_slab) {
      cudaFree(bk.d_kv_slab);
      bk.d_kv_slab = nullptr;
    }
    if (bk.d_fp8_kv_slab) {
      cudaFree(bk.d_fp8_kv_slab);
      bk.d_fp8_kv_slab = nullptr;
    }
    bk.fp8_valid_len = 0u;
    bk.quest_valid_len = 0u;
  }
  if (h_pinned_io_) {
    cudaFreeHost(h_pinned_io_);
    h_pinned_io_ = nullptr;
  }
  if (d_scratch_slab_) {
    cudaFree(d_scratch_slab_);
    d_scratch_slab_ = nullptr;
  }
  if (d_aux_slab_) {
    cudaFree(d_aux_slab_);
    d_aux_slab_ = nullptr;
  }
#endif
  layers_.clear();
  loaded_ = false;
  weight_bytes_ = 0;
  kv_bytes_ = 0;
  scratch_bytes_ = 0;
}

bool MiniCpmoEngine::load(const std::string& glit_path, const std::string& tokenizer_path,
                          WeightArena& arena, std::uint32_t max_ctx, std::uint32_t prefill_chunk,
                          std::string* err_out, const std::string& dspark_path,
                          std::uint32_t bg_max_ctx, std::uint32_t aux_max_ctx, void* stream,
                          std::uint32_t max_concurrent, std::uint32_t slot_max_ctx) {
  unload();
  const auto t0 = std::chrono::steady_clock::now();

  if (!tokenizer_path.empty()) {
    if (!tok_.load(tokenizer_path, err_out)) return false;
  }

  GlitFile gf;
  if (!gf.open(glit_path, err_out)) return false;

  const std::string_view meta = gf.metadata_json();
  (void)meta_get_u32(meta, "num_hidden_layers", cfg_.num_hidden_layers);
  (void)meta_get_u32(meta, "hidden_size", cfg_.hidden_size);
  (void)meta_get_u32(meta, "vocab_size", cfg_.vocab_size);
  (void)meta_get_u32(meta, "bos_token_id", cfg_.bos_token_id);
  (void)meta_get_u32(meta, "eos_token_id", cfg_.eos_token_id);
  (void)meta_get_u32(meta, "pad_token_id", cfg_.pad_token_id);
  (void)meta_get_u32(meta, "linear_num_key_heads", cfg_.linear_num_key_heads);
  (void)meta_get_u32(meta, "linear_num_value_heads", cfg_.linear_num_value_heads);
  (void)meta_get_u32(meta, "linear_head_dim", cfg_.linear_head_dim);
  (void)meta_get_u32(meta, "num_attention_heads", cfg_.num_attention_heads);
  (void)meta_get_u32(meta, "num_key_value_heads", cfg_.num_key_value_heads);
  (void)meta_get_u32(meta, "attn_head_dim", cfg_.attn_head_dim);
  (void)meta_get_u32(meta, "attn_rotary_dim", cfg_.attn_rotary_dim);
  (void)meta_get_float(meta, "rope_theta", cfg_.rope_theta);
  (void)meta_get_float(meta, "rms_norm_eps", cfg_.rms_norm_eps);
  (void)meta_get_u32(meta, "num_experts", cfg_.num_experts);
  (void)meta_get_u32(meta, "num_experts_per_tok", cfg_.num_experts_per_tok);
  (void)meta_get_u32(meta, "moe_intermediate_size", cfg_.moe_intermediate_size);
  (void)meta_get_u32(meta, "shared_expert_intermediate_size", cfg_.shared_expert_intermediate_size);

  std::string dense_dt, lm_dt;
  if (meta_get_str(meta, "dense_dtype", dense_dt)) cfg_.dense_is_nvfp4 = (dense_dt == "nvfp4");
  if (meta_get_str(meta, "lm_head_dtype", lm_dt)) cfg_.lm_head_is_fp8 = (lm_dt != "bf16");

  cfg_.max_ctx = std::max(256u, max_ctx);
  if (const char* mc_env = std::getenv("GLITTER_MINICPMO_MAX_CONCURRENT"); mc_env && *mc_env) {
    const int v = std::atoi(mc_env);
    if (v >= 1 && v <= kMaxBanks) max_concurrent = static_cast<std::uint32_t>(v);
  }
  if (const char* sc_env = std::getenv("GLITTER_MINICPMO_SLOT_CTX"); sc_env && *sc_env) {
    const unsigned long v = std::strtoul(sc_env, nullptr, 10);
    if (v >= 256ul) slot_max_ctx = static_cast<std::uint32_t>(v);
  }
  cfg_.max_concurrent = std::clamp(max_concurrent, 1u, static_cast<std::uint32_t>(kMaxBanks));
  cfg_.slot_max_ctx = (cfg_.max_ctx >= 4096u) ? std::min(cfg_.max_ctx, slot_max_ctx) : 0u;
  cfg_.bg_max_ctx = (cfg_.max_ctx >= 4096u) ? std::min(cfg_.max_ctx, bg_max_ctx) : 0u;
  cfg_.aux_max_ctx = (cfg_.max_ctx >= 4096u) ? std::min(cfg_.max_ctx, aux_max_ctx) : 0u;
  cfg_.prefill_chunk = std::clamp(prefill_chunk, 128u, 16384u);

  const char* cg_env = std::getenv("GLITTER_MINICPMO_CUDA_GRAPHS");
  allow_cuda_graphs_ = !(cg_env && std::strcmp(cg_env, "0") == 0);
  const char* h32_env = std::getenv("GLITTER_MINICPMO_GDN_F32");
  gdn_h_bf16_ = !(h32_env && std::strcmp(h32_env, "1") == 0);
  const char* bf16_attn_env = std::getenv("GLITTER_MINICPMO_BF16_ATTN");
  use_bf16_attn_ = (bf16_attn_env && std::strcmp(bf16_attn_env, "1") == 0);
  auto env_eq = [](const char* name, const char* val) {
    const char* e = std::getenv(name);
    return (e && std::strcmp(e, val) == 0);
  };
  // Default (v0.4.4): Quest-Hybrid-FP8 long-context prefill (<=16K 100% Exact Dense FP8;
  // >16K retrieval layers L4 & L5 Exact Dense FP8 + 8 layers Quest min/max NVFP4, a=0.5, b=1024,
  // qpool=1, MC=0, 256-aligned 512-tok dense tail) + 100% Exact Dense FP8 decode.
  // Escape hatch: GLITTER_MINICPMO_FORCE_DENSE=1 (or GLITTER_MINICPMO_DENSE_PREFILL=1) forces
  // 100% Exact Dense FP8 prefill on all 10 full-attention layers.
  const bool opt_smq2_all = env_eq("GLITTER_MINICPMO_SMQ2_ATTN", "1");
  force_dense_prefill_ =
      env_eq("GLITTER_MINICPMO_FORCE_DENSE", "1") || env_eq("GLITTER_MINICPMO_DENSE_PREFILL", "1");
  force_dense_decode_ = !(opt_smq2_all || env_eq("GLITTER_MINICPMO_SMQ2_DECODE", "1") ||
                          env_eq("GLITTER_MINICPMO_DENSE_DECODE", "0"));
  if (env_eq("GLITTER_MINICPMO_FORCE_DENSE", "1") || env_eq("GLITTER_MINICPMO_DENSE_DECODE", "1")) {
    force_dense_decode_ = true;
  }

  // Stream the ENTIRE 256B-aligned `.glit` payload slab into ONE contiguous WeightArena region!
  const std::size_t payload_sz = gf.payload_bytes();
  std::byte* slab = arena.alloc(payload_sz, 256);
  if (!slab) {
    if (err_out) *err_out = "WeightArena OOM for MiniCPM-o payload slab";
    return false;
  }
  const bool dst_is_device = (arena.mem_kind() != MemKind::HostAligned);
  if (!gf.load_payload_into(slab, dst_is_device, err_out)) return false;
  weight_bytes_ = payload_sz;

  // Bind core embeddings & LM head pointers directly into the loaded slab
  embed_tokens_ = resolve_tensor(gf, slab, "embed_tokens", err_out);
  final_norm_ = resolve_tensor(gf, slab, "final_norm", err_out);
  if (!embed_tokens_ || !final_norm_) return false;

  if (cfg_.lm_head_is_fp8) {
    lm_head_w_ = resolve_tensor(gf, slab, "lm_head.w", err_out);
    lm_head_row_scales_ =
        static_cast<const float*>(resolve_tensor(gf, slab, "lm_head.s", err_out));
    if (!lm_head_w_ || !lm_head_row_scales_) return false;
  } else {
    lm_head_w_ = resolve_tensor(gf, slab, "lm_head", err_out);
    if (!lm_head_w_) return false;
  }

  auto load_nvfp4_or_bf16 = [&](const std::string& pfx, std::uint32_t N, std::uint32_t K,
                                bool is_nvfp4, Nvfp4LinearView& out) -> bool {
    out.N = N;
    out.K = K;
    if (is_nvfp4) {
      float s2 = 1.0f;
      out.q = static_cast<const std::uint8_t*>(
          resolve_tensor(gf, slab, pfx + ".q", err_out, &s2));
      out.s = static_cast<const std::uint8_t*>(
          resolve_tensor(gf, slab, pfx + ".s", err_out));
      out.s2 = s2;
      return out.q != nullptr && out.s != nullptr;
    }
    out.bf16 = resolve_tensor(gf, slab, pfx, err_out);
    return out.bf16 != nullptr;
  };

  layers_.resize(cfg_.num_hidden_layers);
  struct RawMoeLayer {
    const std::uint8_t* gq{nullptr};
    const std::uint8_t* gs{nullptr};
    const float* gs2{nullptr};
    const std::uint8_t* uq{nullptr};
    const std::uint8_t* us{nullptr};
    const float* us2{nullptr};
    const std::uint8_t* dq{nullptr};
    const std::uint8_t* ds{nullptr};
    const float* ds2{nullptr};
  };
  std::vector<RawMoeLayer> raw_moe(cfg_.num_hidden_layers);

  bool has_all_mx8 = true;
  auto bind_mx8_opt = [&](const std::string& pfx, std::uint32_t N, std::uint32_t K,
                          Nvfp4LinearView& out) -> bool {
    const auto* q = static_cast<const std::uint8_t*>(resolve_tensor_opt(gf, slab, pfx + ".mx8_q"));
    const auto* sc = static_cast<const std::uint8_t*>(resolve_tensor_opt(gf, slab, pfx + ".mx8_s"));
    if (!q || !sc) return false;
    out.N = N;
    out.K = K;
    out.mx8_q = q;
    out.mx8_sc = sc;
    return true;
  };

  std::uint32_t gdn_i = 0u, full_i = 0u;
  for (std::uint32_t i = 0u; i < cfg_.num_hidden_layers; ++i) {
    auto& lw = layers_[i];
    const std::string dp = "L" + std::to_string(i);
    lw.is_full = cfg_.is_full_attn(i);
    lw.input_norm = resolve_tensor(gf, slab, dp + ".input_norm", err_out);
    lw.post_attn_norm = resolve_tensor(gf, slab, dp + ".post_attn_norm", err_out);
    if (!lw.input_norm || !lw.post_attn_norm) return false;

    if (!lw.is_full) {
      lw.gdn_idx = gdn_i++;
      if (!load_nvfp4_or_bf16(dp + ".gdn.qkvz", cfg_.gdn_conv_dim() + cfg_.gdn_val_dim(),
                              cfg_.hidden_size, cfg_.dense_is_nvfp4, lw.gdn_qkvz))
        return false;
      lw.gdn_ba_w = resolve_tensor(gf, slab, dp + ".gdn.ba_w", err_out);
      lw.gdn_conv_w = resolve_tensor(gf, slab, dp + ".gdn.conv_w", err_out);
      lw.gdn_a_log =
          static_cast<const float*>(resolve_tensor(gf, slab, dp + ".gdn.a_log", err_out));
      lw.gdn_dt_bias = static_cast<const float*>(
          resolve_tensor(gf, slab, dp + ".gdn.dt_bias", err_out));
      lw.gdn_norm_w = resolve_tensor(gf, slab, dp + ".gdn.norm_w", err_out);
      if (!lw.gdn_ba_w || !lw.gdn_conv_w || !lw.gdn_a_log || !lw.gdn_dt_bias || !lw.gdn_norm_w)
        return false;
      if (!load_nvfp4_or_bf16(dp + ".gdn.out", cfg_.hidden_size, cfg_.gdn_val_dim(),
                              cfg_.dense_is_nvfp4, lw.gdn_out))
        return false;
      if (!bind_mx8_opt(dp + ".gdn.qkvz", lw.gdn_qkvz.N, lw.gdn_qkvz.K, lw.gdn_qkvz) ||
          !bind_mx8_opt(dp + ".gdn.out", lw.gdn_out.N, lw.gdn_out.K, lw.gdn_out)) {
        has_all_mx8 = false;
      }
    } else {
      lw.full_idx = full_i++;
      if (!load_nvfp4_or_bf16(dp + ".attn.qkv", 2u * cfg_.attn_q_dim() + 2u * cfg_.attn_kv_dim(),
                              cfg_.hidden_size, cfg_.dense_is_nvfp4, lw.attn_qkv))
        return false;
      lw.attn_q_norm = resolve_tensor(gf, slab, dp + ".attn.q_norm", err_out);
      lw.attn_k_norm = resolve_tensor(gf, slab, dp + ".attn.k_norm", err_out);
      if (!lw.attn_q_norm || !lw.attn_k_norm) return false;
      if (!load_nvfp4_or_bf16(dp + ".attn.o", cfg_.hidden_size, cfg_.attn_q_dim(),
                              cfg_.dense_is_nvfp4, lw.attn_o))
        return false;
      if (!bind_mx8_opt(dp + ".attn.qkv", lw.attn_qkv.N, lw.attn_qkv.K, lw.attn_qkv) ||
          !bind_mx8_opt(dp + ".attn.o", lw.attn_o.N, lw.attn_o.K, lw.attn_o)) {
        has_all_mx8 = false;
      }
    }

    lw.moe_router = resolve_tensor(gf, slab, dp + ".moe.router", err_out);
    lw.moe_sh_gate_w = resolve_tensor(gf, slab, dp + ".moe.sh_gate_w", err_out);
    if (!lw.moe_router || !lw.moe_sh_gate_w) return false;
    if (!load_nvfp4_or_bf16(dp + ".moe.sh_gate", cfg_.shared_expert_intermediate_size,
                            cfg_.hidden_size, true, lw.moe_sh_gate))
      return false;
    if (!load_nvfp4_or_bf16(dp + ".moe.sh_up", cfg_.shared_expert_intermediate_size,
                            cfg_.hidden_size, true, lw.moe_sh_up))
      return false;
    if (!load_nvfp4_or_bf16(dp + ".moe.sh_down", cfg_.hidden_size,
                            cfg_.shared_expert_intermediate_size, true, lw.moe_sh_down))
      return false;
    if (!bind_mx8_opt(dp + ".moe.sh_gate_up", 2u * cfg_.shared_expert_intermediate_size,
                      cfg_.hidden_size, lw.moe_sh_gate_up) ||
        !bind_mx8_opt(dp + ".moe.sh_down", cfg_.hidden_size, cfg_.shared_expert_intermediate_size,
                      lw.moe_sh_down)) {
      has_all_mx8 = false;
    }

    auto& rm = raw_moe[i];
    rm.gq = static_cast<const std::uint8_t*>(resolve_tensor(gf, slab, dp + ".moe.gate.q", err_out));
    rm.gs = static_cast<const std::uint8_t*>(resolve_tensor(gf, slab, dp + ".moe.gate.s", err_out));
    rm.gs2 = static_cast<const float*>(resolve_tensor(gf, slab, dp + ".moe.gate.s2", err_out));
    rm.uq = static_cast<const std::uint8_t*>(resolve_tensor(gf, slab, dp + ".moe.up.q", err_out));
    rm.us = static_cast<const std::uint8_t*>(resolve_tensor(gf, slab, dp + ".moe.up.s", err_out));
    rm.us2 = static_cast<const float*>(resolve_tensor(gf, slab, dp + ".moe.up.s2", err_out));
    rm.dq = static_cast<const std::uint8_t*>(resolve_tensor(gf, slab, dp + ".moe.down.q", err_out));
    rm.ds = static_cast<const std::uint8_t*>(resolve_tensor(gf, slab, dp + ".moe.down.s", err_out));
    rm.ds2 = static_cast<const float*>(resolve_tensor(gf, slab, dp + ".moe.down.s2", err_out));
    if (!rm.gq || !rm.gs || !rm.gs2 || !rm.uq || !rm.us || !rm.us2 || !rm.dq || !rm.ds || !rm.ds2)
      return false;
  }

  // Optional omnimodal submodules (zero-copy pointers into the loaded slab)
  if (!audio_.load(gf, slab, err_out)) return false;
  if (!vision_.load(gf, slab, err_out)) return false;
  if (!tts_.load(gf, slab, err_out)) return false;

  const char* env_mx8 = std::getenv("GLITTER_MINICPMO_PREFILL_MXFP8");
  prefill_mxfp8_ = has_all_mx8 && !(env_mx8 && std::strcmp(env_mx8, "0") == 0);

#if GLITTER_HAS_CUDA
  auto s = static_cast<cudaStream_t>(stream);

  // Build auxiliary GPU slab: swizzled dense NVFP4/MXFP8 scales + MoE ptr/alpha tables + Wave 5E-8 Q2 LM head
  std::size_t swz_bytes = 0;
  for (const auto& lw : layers_) {
    if (cfg_.dense_is_nvfp4) {
      if (!lw.is_full) {
        swz_bytes += align256(nvfp4_swz_scale_bytes(lw.gdn_qkvz.N, lw.gdn_qkvz.K));
        swz_bytes += align256(nvfp4_swz_scale_bytes(lw.gdn_out.N, lw.gdn_out.K));
      } else {
        swz_bytes += align256(nvfp4_swz_scale_bytes(lw.attn_qkv.N, lw.attn_qkv.K));
        swz_bytes += align256(nvfp4_swz_scale_bytes(lw.attn_o.N, lw.attn_o.K));
      }
    }
    if (prefill_mxfp8_) {
      if (!lw.is_full) {
        swz_bytes += align256(nvfp4_swz_scale_bytes(lw.gdn_qkvz.N, lw.gdn_qkvz.K >> 1));
        swz_bytes += align256(nvfp4_swz_scale_bytes(lw.gdn_out.N, lw.gdn_out.K >> 1));
      } else {
        swz_bytes += align256(nvfp4_swz_scale_bytes(lw.attn_qkv.N, lw.attn_qkv.K >> 1));
        swz_bytes += align256(nvfp4_swz_scale_bytes(lw.attn_o.N, lw.attn_o.K >> 1));
      }
      swz_bytes += align256(nvfp4_swz_scale_bytes(lw.moe_sh_gate_up.N, lw.moe_sh_gate_up.K >> 1));
      swz_bytes += align256(nvfp4_swz_scale_bytes(lw.moe_sh_down.N, lw.moe_sh_down.K >> 1));
    }
    swz_bytes += align256(nvfp4_swz_scale_bytes(lw.moe_sh_gate.N, lw.moe_sh_gate.K));
    swz_bytes += align256(nvfp4_swz_scale_bytes(lw.moe_sh_up.N, lw.moe_sh_up.K));
    swz_bytes += align256(nvfp4_swz_scale_bytes(lw.moe_sh_down.N, lw.moe_sh_down.K));
    // Merged [2*I, H] shared gate+up NVFP4 packed weights + row-major temp + swizzled scales
    const std::uint32_t sh_2i = lw.moe_sh_gate.N + lw.moe_sh_up.N;
    swz_bytes += align256(static_cast<std::size_t>(sh_2i) * (lw.moe_sh_gate.K >> 1));
    swz_bytes += align256(static_cast<std::size_t>(sh_2i) * (lw.moe_sh_gate.K >> 4));
    swz_bytes += align256(nvfp4_swz_scale_bytes(sh_2i, lw.moe_sh_gate.K));
  }

  const std::uint32_t E = cfg_.num_experts;
  const std::size_t moe_tbl_per_layer =
      align256(E * sizeof(std::uint64_t)) * 6u + align256(E * sizeof(float)) * 4u +
      align256(static_cast<std::size_t>(E) * cfg_.hidden_size) +
      align256(E * sizeof(float)) +
      align256(static_cast<std::size_t>(E) * (cfg_.hidden_size >> 1)) +
      align256(static_cast<std::size_t>(E) * (cfg_.hidden_size >> 4)) +
      align256(E * sizeof(float));
  const std::size_t q2_ntiles = (static_cast<std::size_t>(cfg_.vocab_size) + 15u) >> 4;
  const std::size_t q2_groups = static_cast<std::size_t>(cfg_.hidden_size) >> 5;
  const std::size_t q2_scale_groups = static_cast<std::size_t>(cfg_.hidden_size) >> 7;
  const std::size_t q2_codes_bytes = align256(q2_ntiles * q2_groups * 32u * sizeof(std::uint32_t));
  const std::size_t q2_scales_bytes = align256(q2_ntiles * q2_scale_groups * 16u * sizeof(std::uint32_t));
  const std::size_t q2_work_bytes =
      align256(kMaxVerifyK * sizeof(int)) + align256(2u * kMaxVerifyK * sizeof(std::uint32_t)) +
      align256(static_cast<std::size_t>(kMaxVerifyK) * 2048u * sizeof(std::uint32_t));

  const std::size_t aux_total =
      swz_bytes + cfg_.num_hidden_layers * moe_tbl_per_layer + q2_codes_bytes + q2_scales_bytes +
      q2_work_bytes;
  if (cudaMalloc(&d_aux_slab_, aux_total) != cudaSuccess) {
    if (err_out) *err_out = "MiniCpmoEngine cudaMalloc aux slab failed";
    return false;
  }
  auto* ap = static_cast<std::uint8_t*>(d_aux_slab_);
  std::size_t ao = 0;
  auto alloc_a = [&](std::size_t n) -> void* {
    void* p = ap + ao;
    ao += align256(n);
    return p;
  };

  auto swizzle_view = [&](Nvfp4LinearView& v) {
    if (!v.s) return;
    auto* dst = static_cast<std::uint8_t*>(alloc_a(nvfp4_swz_scale_bytes(v.N, v.K)));
    launch_swizzle_nvfp4_scales(v.s, dst, v.N, v.K, stream);
    v.s_swz = dst;
  };
  auto swizzle_mx8_view = [&](Nvfp4LinearView& v) {
    if (!v.mx8_sc) return;
    auto* dst = static_cast<std::uint8_t*>(alloc_a(nvfp4_swz_scale_bytes(v.N, v.K >> 1)));
    launch_swizzle_nvfp4_scales(v.mx8_sc, dst, v.N, v.K >> 1, stream);
    v.mx8_sc_swz = dst;
  };

  std::vector<std::uint64_t> h_ptrs(E);
  std::vector<float> h_s2(E);
  std::vector<float> h_alpha(E);
  std::vector<float> h_g2(E, kW4A4ActInvG);

  const std::size_t gu_q_stride =
      static_cast<std::size_t>(cfg_.moe_intermediate_size) * (cfg_.hidden_size / 2u);
  const std::size_t gu_s_stride =
      static_cast<std::size_t>(cfg_.moe_intermediate_size) * (cfg_.hidden_size / 16u);
  const std::size_t dn_q_stride =
      static_cast<std::size_t>(cfg_.hidden_size) * (cfg_.moe_intermediate_size / 2u);
  const std::size_t dn_s_stride =
      static_cast<std::size_t>(cfg_.hidden_size) * (cfg_.moe_intermediate_size / 16u);

  for (std::uint32_t i = 0u; i < cfg_.num_hidden_layers; ++i) {
    auto& lw = layers_[i];
    if (cfg_.dense_is_nvfp4) {
      if (!lw.is_full) {
        swizzle_view(lw.gdn_qkvz);
        swizzle_view(lw.gdn_out);
      } else {
        swizzle_view(lw.attn_qkv);
        swizzle_view(lw.attn_o);
      }
    }
    swizzle_view(lw.moe_sh_gate);
    swizzle_view(lw.moe_sh_up);
    swizzle_view(lw.moe_sh_down);
    if (prefill_mxfp8_) {
      if (!lw.is_full) {
        swizzle_mx8_view(lw.gdn_qkvz);
        swizzle_mx8_view(lw.gdn_out);
      } else {
        swizzle_mx8_view(lw.attn_qkv);
        swizzle_mx8_view(lw.attn_o);
      }
      swizzle_mx8_view(lw.moe_sh_gate_up);
      swizzle_mx8_view(lw.moe_sh_down);
    }

    // Build merged [2*I, H] shared gate+up NVFP4 matrix for single-GEMM prefill!
    {
      const std::uint32_t sh_i = lw.moe_sh_gate.N;
      const std::uint32_t sh_k = lw.moe_sh_gate.K;
      const std::uint32_t sh_2i = sh_i * 2u;
      const std::size_t half_q = static_cast<std::size_t>(sh_i) * (sh_k >> 1);
      const std::size_t half_s = static_cast<std::size_t>(sh_i) * (sh_k >> 4);
      auto* mq = static_cast<std::uint8_t*>(alloc_a(half_q * 2u));
      auto* ms = static_cast<std::uint8_t*>(alloc_a(half_s * 2u));
      auto* mswz = static_cast<std::uint8_t*>(alloc_a(nvfp4_swz_scale_bytes(sh_2i, sh_k)));
      cudaMemcpyAsync(mq, lw.moe_sh_gate.q, half_q, cudaMemcpyDeviceToDevice, s);
      cudaMemcpyAsync(mq + half_q, lw.moe_sh_up.q, half_q, cudaMemcpyDeviceToDevice, s);
      cudaMemcpyAsync(ms, lw.moe_sh_gate.s, half_s, cudaMemcpyDeviceToDevice, s);
      cudaMemcpyAsync(ms + half_s, lw.moe_sh_up.s, half_s, cudaMemcpyDeviceToDevice, s);
      launch_swizzle_nvfp4_scales(ms, mswz, sh_2i, sh_k, stream);
      const float avg_s2 = 0.5f * (lw.moe_sh_gate.s2 + lw.moe_sh_up.s2);
      const float safe_s2 = (avg_s2 > 0.0f) ? avg_s2 : 1.0f;
      lw.moe_sh_gate_up.q = mq;
      lw.moe_sh_gate_up.s = ms;
      lw.moe_sh_gate_up.s_swz = mswz;
      lw.moe_sh_gate_up.s2 = safe_s2;
      lw.moe_sh_gate_up.N = sh_2i;
      lw.moe_sh_gate_up.K = sh_k;
      lw.moe_sh_scale_g = lw.moe_sh_gate.s2 / safe_s2;
      lw.moe_sh_scale_u = lw.moe_sh_up.s2 / safe_s2;
    }

    const auto& rm = raw_moe[i];
    auto& mp = lw.moe_routed;
    mp.gate_s2 = rm.gs2;
    mp.up_s2 = rm.us2;
    mp.down_s2 = rm.ds2;
    mp.input_g1 = kW4A4ActInvG;

    auto upload_ptr_tbl = [&](const std::uint8_t* base_p, std::size_t stride) {
      for (std::uint32_t e = 0u; e < E; ++e) {
        h_ptrs[e] = reinterpret_cast<std::uint64_t>(base_p + e * stride);
      }
      auto* dst = static_cast<std::uint64_t*>(alloc_a(E * sizeof(std::uint64_t)));
      cudaMemcpyAsync(dst, h_ptrs.data(), E * sizeof(std::uint64_t), cudaMemcpyHostToDevice, s);
      return dst;
    };
    auto upload_alpha_tbl = [&](const float* d_s2_src) {
      cudaMemcpyAsync(h_s2.data(), d_s2_src, E * sizeof(float), cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
      for (std::uint32_t e = 0u; e < E; ++e) h_alpha[e] = h_s2[e] * kW4A4ActG;
      auto* dst = static_cast<float*>(alloc_a(E * sizeof(float)));
      cudaMemcpyAsync(dst, h_alpha.data(), E * sizeof(float), cudaMemcpyHostToDevice, s);
      return dst;
    };

    mp.gate_q_ptrs = upload_ptr_tbl(rm.gq, gu_q_stride);
    mp.gate_sc_ptrs = upload_ptr_tbl(rm.gs, gu_s_stride);
    mp.up_q_ptrs = upload_ptr_tbl(rm.uq, gu_q_stride);
    mp.up_sc_ptrs = upload_ptr_tbl(rm.us, gu_s_stride);
    mp.down_q_ptrs = upload_ptr_tbl(rm.dq, dn_q_stride);
    mp.down_sc_ptrs = upload_ptr_tbl(rm.ds, dn_s_stride);
    mp.gate_alpha = upload_alpha_tbl(rm.gs2);
    mp.up_alpha = upload_alpha_tbl(rm.us2);
    mp.down_alpha = upload_alpha_tbl(rm.ds2);
    auto* d_g2 = static_cast<float*>(alloc_a(E * sizeof(float)));
    cudaMemcpyAsync(d_g2, h_g2.data(), E * sizeof(float), cudaMemcpyHostToDevice, s);
    mp.act_gscale = d_g2;

    // One-time load-time row-wise FP8 & per-row-s2 NVFP4 quantization of MoE router weights
    auto* rtr_fp8 =
        static_cast<std::uint8_t*>(alloc_a(static_cast<std::size_t>(E) * cfg_.hidden_size));
    auto* rtr_sc = static_cast<float*>(alloc_a(E * sizeof(float)));
    launch_quant_bf16_to_fp8_rowwise(lw.moe_router, rtr_fp8, rtr_sc, E, cfg_.hidden_size, stream);
    lw.moe_router_fp8 = rtr_fp8;
    lw.moe_router_sc = rtr_sc;
    if (cfg_.hidden_size == 2048u) {
      auto* rtr_q =
          static_cast<std::uint8_t*>(alloc_a(static_cast<std::size_t>(E) * (cfg_.hidden_size >> 1)));
      auto* rtr_s =
          static_cast<std::uint8_t*>(alloc_a(static_cast<std::size_t>(E) * (cfg_.hidden_size >> 4)));
      auto* rtr_s2 = static_cast<float*>(alloc_a(E * sizeof(float)));
      launch_quant_bf16_to_nvfp4_rowwise(lw.moe_router, rtr_q, rtr_s, rtr_s2, E, cfg_.hidden_size,
                                         stream);
      lw.moe_router_fp4_q = rtr_q;
      lw.moe_router_fp4_s = rtr_s;
      lw.moe_router_fp4_s2 = rtr_s2;
    }
  }

  // Build Wave 5E-8 Q2-screened exact LM head (0-ULP vs exact FP8/BF16, ~0.55 ms!)
  d_q2_codes_ = static_cast<std::uint32_t*>(alloc_a(q2_codes_bytes));
  d_q2_scales_ = alloc_a(q2_scales_bytes);
  d_q2_row_max_ = static_cast<int*>(alloc_a(kMaxVerifyK * sizeof(int)));
  d_q2_cand_count_ = static_cast<std::uint32_t*>(alloc_a(2u * kMaxVerifyK * sizeof(std::uint32_t)));
  d_q2_cand_ids_ = static_cast<std::uint32_t*>(
      alloc_a(static_cast<std::size_t>(kMaxVerifyK) * 2048u * sizeof(std::uint32_t)));
  launch_lm_head_q2_build(lm_head_w_, lm_head_row_scales_, cfg_.lm_head_is_fp8, d_q2_codes_,
                          d_q2_scales_, cfg_.vocab_size, cfg_.hidden_size, stream);

  // Pre-tune SM121 cuBLASLt NVFP4 W4A4 and BF16->F32 router algorithms for all MiniCPM-o shapes
  if (cfg_.dense_is_nvfp4) {
    const std::pair<std::uint32_t, std::uint32_t> shapes[] = {
        {cfg_.gdn_conv_dim() + cfg_.gdn_val_dim(), cfg_.hidden_size},          // 12288 x 2048
        {cfg_.hidden_size, cfg_.gdn_val_dim()},                                // 2048 x 4096
        {2u * cfg_.attn_q_dim() + 2u * cfg_.attn_kv_dim(), cfg_.hidden_size},  // 9216 x 2048
        {2u * cfg_.shared_expert_intermediate_size, cfg_.hidden_size},         // 1024 x 2048
        {cfg_.shared_expert_intermediate_size, cfg_.hidden_size},              // 512 x 2048
        {cfg_.hidden_size, cfg_.shared_expert_intermediate_size},              // 2048 x 512
    };
    prepare_cublaslt_nvfp4_shapes(shapes, 6u, cfg_.prefill_chunk, stream);
  }
  {
    const std::pair<std::uint32_t, std::uint32_t> rtr_shapes[] = {
        {cfg_.num_experts, cfg_.hidden_size},  // 256 x 2048 BF16->F32 router
    };
    prepare_cublaslt_bf16_f32_shapes(rtr_shapes, 1u, cfg_.prefill_chunk, stream);
  }
  cudaStreamSynchronize(s);
#endif

  if (!init_runtime_buffers(stream, err_out)) {
    unload();
    return false;
  }
#if GLITTER_HAS_CUDA
  if (prefill_mxfp8_ && layers_.size() >= 4u) {
    const auto& l0 = layers_[0];
    const auto& l3 = layers_[3];
    const std::uint32_t tune_ms[] = {8192u, 16384u};
    for (std::uint32_t tm : tune_ms) {
      if (tm > cfg_.prefill_chunk) continue;
      if (l0.gdn_qkvz.mx8_q)
        launch_cublaslt_mxfp8_gemm(d_act_fp4_, d_act_sf_swz_, l0.gdn_qkvz.mx8_q, l0.gdn_qkvz.mx8_sc_swz, d_proj_big_, tm, l0.gdn_qkvz.N, l0.gdn_qkvz.K, stream, 0.0f, nullptr);
      if (l0.gdn_out.mx8_q)
        launch_cublaslt_mxfp8_gemm(d_aux_fp4_, d_aux_sf_swz_, l0.gdn_out.mx8_q, l0.gdn_out.mx8_sc_swz, d_sub_out_, tm, l0.gdn_out.N, l0.gdn_out.K, stream, 1.0f, d_sub_out_);
      if (l3.attn_qkv.mx8_q)
        launch_cublaslt_mxfp8_gemm(d_act_fp4_, d_act_sf_swz_, l3.attn_qkv.mx8_q, l3.attn_qkv.mx8_sc_swz, d_proj_big_, tm, l3.attn_qkv.N, l3.attn_qkv.K, stream, 0.0f, nullptr);
      if (l3.attn_o.mx8_q)
        launch_cublaslt_mxfp8_gemm(d_aux_fp4_, d_aux_sf_swz_, l3.attn_o.mx8_q, l3.attn_o.mx8_sc_swz, d_sub_out_, tm, l3.attn_o.N, l3.attn_o.K, stream, 1.0f, d_sub_out_);
      if (l0.moe_sh_gate_up.mx8_q)
        launch_cublaslt_mxfp8_gemm(d_aux_fp4_, d_aux_sf_swz_, l0.moe_sh_gate_up.mx8_q, l0.moe_sh_gate_up.mx8_sc_swz, d_sh_gate_, tm, l0.moe_sh_gate_up.N, l0.moe_sh_gate_up.K, stream, 0.0f, nullptr);
      if (l0.moe_sh_down.mx8_q)
        launch_cublaslt_mxfp8_gemm(d_aux_fp4_, d_aux_sf_swz_, l0.moe_sh_down.mx8_q, l0.moe_sh_down.mx8_sc_swz, d_sh_out_, tm, l0.moe_sh_down.N, l0.moe_sh_down.K, stream, 0.0f, nullptr);
    }
    cudaStreamSynchronize(s);
  }
#endif

  if (!dspark_path.empty()) {
    if (!dspark_.load(dspark_path, num_banks_, cfg_.vocab_size, stream, err_out)) {
      std::fprintf(stderr, "[glitter-minicpmo] WARNING: DSpark load failed (%s); running without drafter\n",
                   err_out ? err_out->c_str() : "unknown");
      if (err_out) err_out->clear();
    } else {
      (void)dspark_.build_hot_vocab(lm_head_w_, lm_head_row_scales_, cfg_.lm_head_is_fp8,
                                    cfg_.vocab_size, cfg_.hidden_size, stream, nullptr);
    }
  }

  loaded_ = true;
  const char* attn_mode =
      use_bf16_attn_
          ? "BF16"
          : ((force_dense_prefill_ && force_dense_decode_)
                 ? "Dense-FP8"
                 : (force_dense_decode_ ? "Quest-Hybrid-FP8" : "SMQ2-FP8"));
  std::fprintf(stderr,
               "[glitter-minicpmo] Loaded in %.1f ms (weights %.2f GiB, KV %.2f GiB across %d "
               "banks, scratch %.1f MiB, Prefill=%s, Attn=%s, DSpark=%s, Audio=%s, Vision=%s, TTS=%s)\n",
               elapsed_ms(t0), static_cast<double>(weight_bytes_) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(kv_bytes_) / (1024.0 * 1024.0 * 1024.0), num_banks_,
               static_cast<double>(scratch_bytes_) / (1024.0 * 1024.0),
               prefill_mxfp8_ ? "MXFP8" : "NVFP4", attn_mode,
               dspark_.loaded() ? "ON" : "off", audio_.loaded() ? "ON" : "off",
               vision_.loaded() ? "ON" : "off", tts_.loaded() ? "ON" : "off");
  return true;
}

bool MiniCpmoEngine::init_runtime_buffers(void* stream, std::string* err_out) {
  (void)stream;
  std::uint32_t bank_ctxs[kMaxBanks]{};
  bank_ctxs[0] = cfg_.max_ctx;
  num_banks_ = 1;
  if (cfg_.max_ctx >= 4096u && cfg_.max_concurrent > 1u) {
    const int target = static_cast<int>(std::clamp<std::uint32_t>(cfg_.max_concurrent, 1u, kMaxBanks));
    for (int b = 1; b < target; ++b) {
      std::uint32_t c = cfg_.slot_max_ctx;
      if (b == 1 && cfg_.bg_max_ctx > 0u) c = cfg_.bg_max_ctx;
      else if (b == 2 && cfg_.aux_max_ctx > 0u) c = cfg_.aux_max_ctx;
      if (c == 0u) break;
      bank_ctxs[b] = std::min(cfg_.max_ctx, c);
      num_banks_ = b + 1;
    }
  }

#if !GLITTER_HAS_CUDA
  (void)err_out;
  return true;
#else
  const std::size_t h_elem_bytes = gdn_h_bf16_ ? 2u : 4u;
  const std::size_t one_gdn_h = align256(
      static_cast<std::size_t>(cfg_.linear_num_value_heads) * cfg_.linear_head_dim *
      cfg_.linear_head_dim * h_elem_bytes);
  const std::size_t one_gdn_conv =
      align256(static_cast<std::size_t>(cfg_.gdn_conv_dim()) * cfg_.linear_conv_kernel * 4u);
  const std::size_t gdn_state_per_bank = kNumGdnLayers * (one_gdn_h + one_gdn_conv);

  const std::size_t one_stage_qkv =
      align256(static_cast<std::size_t>(kMaxVerifyK) * cfg_.gdn_conv_dim() * 2u);
  const std::size_t one_stage_gb =
      align256(static_cast<std::size_t>(kMaxVerifyK) * 2u * cfg_.linear_num_value_heads * 4u);
  const std::size_t stage_per_bank = kNumGdnLayers * (one_stage_qkv + one_stage_gb);

  kv_bytes_ = 0;
  for (int b = 0; b < num_banks_; ++b) {
    auto& bk = banks_[b];
    bk.max_ctx = bank_ctxs[b];
    bk.seq_len = 0u;
    bk.rope_pos = 0u;
    bk.gdn_state_bytes = gdn_state_per_bank;

    const std::size_t one_kv =
        align256(static_cast<std::size_t>(bk.max_ctx) * cfg_.attn_kv_dim() * 2u);
    const std::size_t kv_slab_sz = kNumFullLayers * 2u * one_kv;

    // Persistent per-bank FP8 KV shadow (+ lean 144B/slot Quest index for prefill; Q2_g32 only if sparse decode)
    const bool need_q2_index = !use_bf16_attn_ && !force_dense_decode_;
    const bool need_quest_index = !use_bf16_attn_ && (!force_dense_prefill_ || !force_dense_decode_);
    const std::uint32_t max_ctx_pad64 = (bk.max_ctx + 63u) & ~63u;
    const std::uint32_t fp8_stride_blks = max_ctx_pad64 >> 2;
    const std::uint32_t blk4_stride = fp8_stride_blks;
    const std::size_t nkv_sz = cfg_.num_key_value_heads;
    const std::size_t one_k_fp8 = align256(nkv_sz * max_ctx_pad64 * 256u);
    const std::size_t one_v_fp8 = align256(nkv_sz * fp8_stride_blks * 256u * 4u);
    const std::size_t one_sc = align256(nkv_sz * max_ctx_pad64 * 4u);
    const std::size_t one_k_q2 = need_q2_index ? align256(nkv_sz * max_ctx_pad64 * 16u * 4u) : 0u;
    const std::size_t one_k_q2_sc = need_q2_index ? align256(nkv_sz * max_ctx_pad64 * 8u) : 0u;
    const std::size_t one_k_m4 = need_quest_index ? align256(nkv_sz * blk4_stride * 144u) : 0u;
    const std::size_t one_k_m4_sc = need_quest_index ? align256(nkv_sz * blk4_stride * 4u) : 0u;
    const std::size_t one_fp8_layer =
        one_k_fp8 + one_v_fp8 + 2u * one_sc + one_k_q2 + one_k_q2_sc + one_k_m4 + one_k_m4_sc;
    const std::size_t fp8_slab_sz = kNumFullLayers * one_fp8_layer;

    if (cudaMalloc(&bk.d_kv_slab, kv_slab_sz) != cudaSuccess ||
        cudaMalloc(&bk.d_fp8_kv_slab, fp8_slab_sz) != cudaSuccess ||
        cudaMalloc(&bk.d_gdn_slab, gdn_state_per_bank) != cudaSuccess ||
        cudaMalloc(&bk.d_stage_slab, stage_per_bank) != cudaSuccess) {
      if (err_out) *err_out = "MiniCpmoEngine cudaMalloc KV/FP8/GDN bank failed";
      return false;
    }
    kv_bytes_ += kv_slab_sz + fp8_slab_sz + gdn_state_per_bank + stage_per_bank;
    bk.fp8_valid_len = 0u;
    bk.quest_valid_len = 0u;

    auto* kp = static_cast<std::uint8_t*>(bk.d_kv_slab);
    auto* fp = static_cast<std::uint8_t*>(bk.d_fp8_kv_slab);
    for (std::uint32_t f = 0u; f < kNumFullLayers; ++f) {
      bk.d_k_cache[f] = kp + (2u * f) * one_kv;
      bk.d_v_cache[f] = kp + (2u * f + 1u) * one_kv;

      auto* lp = fp + f * one_fp8_layer;
      std::size_t lo = 0u;
      auto& fv = bk.fp8_layers[f];
      fv.k_fp8 = lp + lo; lo += one_k_fp8;
      fv.v_fp8 = reinterpret_cast<std::uint32_t*>(lp + lo); lo += one_v_fp8;
      fv.k_scale = reinterpret_cast<float*>(lp + lo); lo += one_sc;
      fv.v_scale = reinterpret_cast<float*>(lp + lo); lo += one_sc;
      if (need_q2_index) {
        fv.k_q2 = reinterpret_cast<std::uint32_t*>(lp + lo); lo += one_k_q2;
        fv.k_q2_sc = lp + lo; lo += one_k_q2_sc;
      } else {
        fv.k_q2 = nullptr;
        fv.k_q2_sc = nullptr;
      }
      if (need_quest_index) {
        fv.k_mid_fp8 = lp + lo; lo += one_k_m4;
        fv.k_mid_scale = reinterpret_cast<float*>(lp + lo); lo += one_k_m4_sc;
      } else {
        fv.k_mid_fp8 = nullptr;
        fv.k_mid_scale = nullptr;
      }
      fv.fp8_stride_blks = fp8_stride_blks;
      fv.blk64_stride = blk4_stride;
    }
    auto* gp = static_cast<std::uint8_t*>(bk.d_gdn_slab);
    auto* sp = static_cast<std::uint8_t*>(bk.d_stage_slab);
    for (std::uint32_t g = 0u; g < kNumGdnLayers; ++g) {
      bk.d_gdn_h[g] = gp + g * (one_gdn_h + one_gdn_conv);
      bk.d_gdn_conv[g] = reinterpret_cast<float*>(gp + g * (one_gdn_h + one_gdn_conv) + one_gdn_h);
      bk.d_stage_qkv[g] = sp + g * (one_stage_qkv + one_stage_gb);
      bk.d_stage_gb[g] =
          reinterpret_cast<float*>(sp + g * (one_stage_qkv + one_stage_gb) + one_stage_qkv);
    }
    for (const auto& lw : layers_) {
      if (!lw.is_full) {
        const std::uint32_t g = lw.gdn_idx;
        bk.commit_descs[g] = GdnCommitLayerDesc{bk.d_gdn_h[g], bk.d_gdn_conv[g],
                                                bk.d_stage_qkv[g], bk.d_stage_gb[g], lw.gdn_conv_w};
      }
    }
    cudaMemset(bk.d_gdn_slab, 0, gdn_state_per_bank);

    // Pre-allocate prefix checkpoint GPU slots (~33.75 MiB each): 4 on primary bank 0, 2 per slot
    const std::uint32_t n_ckpts = (b == 0) ? 4u : 2u;
    bk.checkpoints.resize(n_ckpts);
    for (auto& ck : bk.checkpoints) {
      if (cudaMalloc(&ck.d_gdn_snapshot, gdn_state_per_bank) != cudaSuccess) {
        if (err_out) *err_out = "MiniCpmoEngine cudaMalloc prefix checkpoint failed";
        return false;
      }
      kv_bytes_ += gdn_state_per_bank;
    }
  }

  // Allocate shared scratch slab
  const std::size_t C = cfg_.prefill_chunk;
  const std::size_t H = cfg_.hidden_size;
  const std::size_t I = cfg_.moe_intermediate_size;
  const std::size_t K_top = cfg_.num_experts_per_tok;
  const std::size_t max_q_groups = (C + 15u) >> 4;  // 16-tok query tiles (1024 for C=16384)

  std::size_t sb = 0;
  sb += align256(C * 4u) * 5u;                              // tok_ids, pos_t/h/w, mm_map
  sb += align256(256u) * 3u;                                // step_pos (16x2), fuse_commit, suppress (16)
  sb += align256(C * H * 2u) * 4u;                          // hidden, normed, sub_out, sh_out
  sb += align256(C * 12288u * 2u);                          // proj_big
  sb += align256(C * 8192u * 2u);                           // qkv_conv
  sb += align256(C * 4096u * 2u) * 3u;                      // z_or_q, gdn_raw_or_gate, attn_o_raw
  sb += align256(C * I * 2u) * 2u;                          // sh_gate, sh_up
  sb += align256(C * 64u * 4u);                             // gdn_gates
  sb += align256(32u * 128u * 128u * 4u);                   // gdn_h_f32_tmp
  sb += align256(C * cfg_.num_experts * 4u);                // router_logits
  sb += align256(C * K_top * 4u) * 2u;                      // topk_ids, topk_weights
  sb += align256(C * 4096u) * 2u;                           // act_fp4, aux_fp4 (MXFP8 K=4096)
  sb += align256(nvfp4_swz_scale_bytes(static_cast<std::uint32_t>(C), 4096u)) * 2u;
  sb += align256(C * (H / 2u));                             // moe_a_q
  sb += align256(C * (H / 16u));                            // moe_a_sc
  sb += align256(C * K_top * (I / 2u));                     // moe_act_q
  sb += align256(C * K_top * (I / 16u));                    // moe_act_sc
  sb += align256(C * K_top * H * 2u);                       // moe_down_out / tc3_slots
  sb += align256((cfg_.num_experts + 1u) * 4u);             // moe_offsets
  sb += align256(C * K_top * 4u) * 2u;                      // sorted_tok, tok_to_perm
  sb += align256((2u * cfg_.num_experts + (C * K_top) / 64u + (C * K_top) / 128u + 64u) * 4u);  // moe_tile_desc
  sb += align256(64u);                                      // moe_tile_cnt
  sb += align256(8192u * 4u);                               // tc3_ws
  sb += align256((1024u + 64u) * I * 2u);                   // tc3_act
  sb += align256(max_q_groups * cfg_.num_key_value_heads * kMaxSparseSelBlks * 2u);  // blk_lists
  sb += align256(max_q_groups * cfg_.num_key_value_heads * 2u);                       // blk_counts
  sb += align256(max_q_groups * cfg_.num_key_value_heads * 4u);                        // blk_mc_weight
  sb += align256(kMaxVerifyK * cfg_.num_key_value_heads * kSmq2MaxBlks * 8u * 2u);    // decode_blk_scores (FP16)
  sb += align256(kMaxVerifyK * cfg_.num_key_value_heads * 8u * 4u);                   // decode_head_max (i32)
  sb += align256(kMaxVerifyK * 2u * kMaxAttnSplits * 8u * 256u * 4u);  // split_o
  sb += align256(kMaxVerifyK * 2u * kMaxAttnSplits * 8u * 2u * 4u);    // split_ml
  sb += align256(C * 5u * H * 2u);                          // dspark_taps
  sb += align256(512u * H * 2u);                            // tts_hidden_cap
  sb += align256(kMaxVerifyK * cfg_.vocab_size * 2u);       // logits
  sb += align256(kMaxVerifyK * 256u * kTopKCap * sizeof(TopKEntry)); // topk_scratch
  sb += align256(kMaxVerifyK * kTopKCap * sizeof(TopKEntry));        // topk_out
  sb += align256(32u * sizeof(ExactLogprobRow));            // logprob_rows
  sb += align256(32u * sizeof(std::uint32_t));              // logprob_targets
  sb += align256(H * 2u);                                   // prev_norm_row

  if (cudaMalloc(&d_scratch_slab_, sb) != cudaSuccess ||
      cudaMallocHost(&h_pinned_io_, sizeof(HostPinnedStepIo)) != cudaSuccess) {
    if (err_out) *err_out = "MiniCpmoEngine cudaMalloc scratch/pinned failed";
    return false;
  }
  scratch_bytes_ = sb;

  auto* sp = static_cast<std::uint8_t*>(d_scratch_slab_);
  std::size_t so = 0;
  auto as = [&](std::size_t n) -> void* {
    void* p = sp + so;
    so += align256(n);
    return p;
  };

  d_tok_ids_ = static_cast<std::uint32_t*>(as(C * 4u));
  d_pos_t_ = static_cast<std::uint32_t*>(as(C * 4u));
  d_pos_h_ = static_cast<std::uint32_t*>(as(C * 4u));
  d_pos_w_ = static_cast<std::uint32_t*>(as(C * 4u));
  d_mm_map_ = static_cast<std::int32_t*>(as(C * 4u));
  d_step_pos_ = static_cast<std::uint32_t*>(as(256u));
  d_fuse_commit_dev_ = static_cast<std::uint32_t*>(as(256u));
  d_suppress_tok_ = static_cast<std::uint32_t*>(as(256u));

  d_hidden_ = as(C * H * 2u);
  d_normed_ = as(C * H * 2u);
  d_sub_out_ = as(C * H * 2u);
  d_sh_out_ = as(C * H * 2u);
  d_proj_big_ = as(C * 12288u * 2u);
  d_qkv_conv_ = as(C * 8192u * 2u);
  d_z_or_q_ = as(C * 4096u * 2u);
  d_gdn_raw_or_gate_ = as(C * 4096u * 2u);
  d_attn_o_raw_ = as(C * 4096u * 2u);
  d_sh_gate_ = as(C * 2u * I * 2u);
  d_sh_up_ = static_cast<std::uint8_t*>(d_sh_gate_) + C * I * 2u;
  d_gdn_gates_ = static_cast<float*>(as(C * 64u * 4u));
  d_gdn_h_f32_tmp_ = static_cast<float*>(as(32u * 128u * 128u * 4u));
  d_router_logits_ = static_cast<float*>(as(C * cfg_.num_experts * 4u));
  d_topk_ids_ = static_cast<std::uint32_t*>(as(C * K_top * 4u));
  d_topk_weights_ = static_cast<float*>(as(C * K_top * 4u));

  d_act_fp4_ = static_cast<std::uint8_t*>(as(C * (4096u / 2u)));
  d_aux_fp4_ = static_cast<std::uint8_t*>(as(C * 4096u));
  d_act_sf_swz_ = static_cast<std::uint8_t*>(
      as(nvfp4_swz_scale_bytes(static_cast<std::uint32_t>(C), 4096u)));
  d_aux_sf_swz_ = static_cast<std::uint8_t*>(
      as(nvfp4_swz_scale_bytes(static_cast<std::uint32_t>(C), 4096u)));

  d_moe_a_q_ = static_cast<std::uint8_t*>(as(C * (H / 2u)));
  d_moe_a_sc_ = static_cast<std::uint8_t*>(as(C * (H / 16u)));
  d_moe_act_q_ = static_cast<std::uint8_t*>(as(C * K_top * (I / 2u)));
  d_moe_act_sc_ = static_cast<std::uint8_t*>(as(C * K_top * (I / 16u)));
  d_moe_down_out_ = as(C * K_top * H * 2u);
  d_moe_offsets_ = static_cast<int*>(as((cfg_.num_experts + 1u) * 4u));
  d_moe_sorted_tok_ = static_cast<int*>(as(C * K_top * 4u));
  d_moe_tok_to_perm_ = static_cast<int*>(as(C * K_top * 4u));
  d_moe_tile_desc_ = static_cast<std::uint32_t*>(
      as((2u * cfg_.num_experts + (C * K_top) / 64u + (C * K_top) / 128u + 64u) * 4u));
  d_moe_tile_cnt_ = static_cast<std::uint32_t*>(as(64u));
  d_tc3_ws_ = static_cast<std::uint32_t*>(as(8192u * 4u));
  cudaMemsetAsync(d_tc3_ws_, 0, 8192u * 4u, static_cast<cudaStream_t>(stream));
  d_tc3_act_ = as((1024u + 64u) * I * 2u);

  d_attn_blk_lists_ = static_cast<std::uint16_t*>(
      as(max_q_groups * cfg_.num_key_value_heads * kMaxSparseSelBlks * 2u));
  d_attn_blk_counts_ =
      static_cast<std::uint16_t*>(as(max_q_groups * cfg_.num_key_value_heads * 2u));
  d_attn_blk_mc_weight_ = static_cast<float*>(
      as(max_q_groups * cfg_.num_key_value_heads * 4u));
  d_decode_blk_scores_ = static_cast<std::uint16_t*>(
      as(kMaxVerifyK * cfg_.num_key_value_heads * kSmq2MaxBlks * 8u * 2u));
  d_decode_head_max_ =
      static_cast<int*>(as(kMaxVerifyK * cfg_.num_key_value_heads * 8u * 4u));
  d_split_o_ = static_cast<float*>(as(kMaxVerifyK * 2u * kMaxAttnSplits * 8u * 256u * 4u));
  d_split_ml_ = static_cast<float*>(as(kMaxVerifyK * 2u * kMaxAttnSplits * 8u * 2u * 4u));

  d_dspark_taps_ = as(C * 5u * H * 2u);
  d_tts_hidden_cap_ = as(512u * H * 2u);
  d_logits_ = as(kMaxVerifyK * cfg_.vocab_size * 2u);
  d_topk_scratch_ =
      static_cast<TopKEntry*>(as(kMaxVerifyK * 256u * kTopKCap * sizeof(TopKEntry)));
  d_topk_out_ = static_cast<TopKEntry*>(as(kMaxVerifyK * kTopKCap * sizeof(TopKEntry)));
  d_logprob_rows_ = static_cast<ExactLogprobRow*>(as(32u * sizeof(ExactLogprobRow)));
  d_logprob_targets_ = static_cast<std::uint32_t*>(as(32u * sizeof(std::uint32_t)));
  d_prev_norm_row_ = as(H * 2u);
  return true;
#endif
}

void MiniCpmoEngine::reset_cache(void* stream, int bank) {
#if GLITTER_HAS_CUDA
  auto s = static_cast<cudaStream_t>(stream);
#else
  (void)stream;
#endif
  for (int b = 0; b < num_banks_; ++b) {
    if (bank >= 0 && b != bank) continue;
    auto& bk = banks_[b];
    bk.seq_len = 0u;
    bk.rope_pos = 0u;
    bk.fp8_valid_len = 0u;
    bk.quest_valid_len = 0u;
    bk.pending_gdn_commit = 0u;
    bk.cached_tokens.clear();
    bk.cache_salt.clear();
    for (auto& ck : bk.checkpoints) {
      ck.tokens.clear();
      ck.cache_salt.clear();
      ck.rope_pos = 0u;
      ck.last_used = 0u;
    }
#if GLITTER_HAS_CUDA
    if (bk.d_gdn_slab) cudaMemsetAsync(bk.d_gdn_slab, 0, bk.gdn_state_bytes, s);
#endif
    dspark_.reset_bank(b);
  }
  if (bank < 0 || bank == 0) {
    audio_.reset_stream_cache();
    tts_.reset();
    duplex_.reset();
  }
}

void MiniCpmoEngine::flush_pending_gdn_commit(int bank, void* stream) {
  auto& bk = banks_[bank];
  if (bk.pending_gdn_commit == 0u) return;
#if GLITTER_HAS_CUDA
  launch_gdn_commit_all_layers(bk.commit_descs, kNumGdnLayers, gdn_h_bf16_, bk.pending_gdn_commit,
                               cfg_.linear_num_key_heads, cfg_.linear_num_value_heads,
                               cfg_.linear_head_dim, cfg_.rms_norm_eps, stream);
#else
  (void)stream;
#endif
  bk.pending_gdn_commit = 0u;
}

void MiniCpmoEngine::save_prefix_checkpoint(int bank, void* stream) {
  auto& bk = banks_[bank];
  if (bk.checkpoints.empty() || bk.cached_tokens.empty()) return;
  flush_pending_gdn_commit(bank, stream);
  // Reuse slot with same token length or LRU slot
  std::size_t best = 0;
  std::uint64_t oldest = UINT64_MAX;
  for (std::size_t i = 0; i < bk.checkpoints.size(); ++i) {
    if (bk.checkpoints[i].tokens == bk.cached_tokens &&
        bk.checkpoints[i].cache_salt == bk.cache_salt) {
      bk.checkpoints[i].last_used = ++bk.ckpt_clock;
      return;
    }
    if (bk.checkpoints[i].tokens.empty()) {
      best = i;
      break;
    }
    if (bk.checkpoints[i].last_used < oldest) {
      oldest = bk.checkpoints[i].last_used;
      best = i;
    }
  }
  auto& ck = bk.checkpoints[best];
  ck.tokens = bk.cached_tokens;
  ck.cache_salt = bk.cache_salt;
  ck.rope_pos = bk.rope_pos;
  ck.last_used = ++bk.ckpt_clock;
#if GLITTER_HAS_CUDA
  cudaMemcpyAsync(ck.d_gdn_snapshot, bk.d_gdn_slab, bk.gdn_state_bytes, cudaMemcpyDeviceToDevice,
                  static_cast<cudaStream_t>(stream));
#endif
}

void MiniCpmoEngine::try_restore_best_prefix(int bank, const std::vector<std::uint32_t>& prompt_ids,
                                             std::string_view cache_salt, bool skip_cache,
                                             void* stream) {
  auto& bk = banks_[bank];
  flush_pending_gdn_commit(bank, stream);

  if (skip_cache) {
    bk.seq_len = 0u;
    bk.rope_pos = 0u;
    bk.fp8_valid_len = 0u;
    bk.quest_valid_len = 0u;
    bk.cached_tokens.clear();
    bk.cache_salt = std::string(cache_salt);
#if GLITTER_HAS_CUDA
    cudaMemsetAsync(bk.d_gdn_slab, 0, bk.gdn_state_bytes, static_cast<cudaStream_t>(stream));
#endif
    dspark_.reset_bank(bank);
    return;
  }

  // Need at least 1 trailing token to prefill so we get logits at the end of prompt.
  const std::size_t max_match = (prompt_ids.size() > 1u) ? (prompt_ids.size() - 1u) : 0u;

  auto is_exact_prefix = [&](const std::vector<std::uint32_t>& cand,
                             std::string_view cand_salt) -> bool {
    if (cand_salt != cache_salt) return false;
    if (cand.empty() || cand.size() > max_match) return false;
    return std::equal(cand.begin(), cand.end(), prompt_ids.begin());
  };

  // 1. Live cache exact prefix? Zero-copy instant hit (0.00 ms)!
  std::size_t best_len =
      is_exact_prefix(bk.cached_tokens, bk.cache_salt) ? bk.cached_tokens.size() : 0u;
  int best_ckpt = -1;

  // 2. Any saved checkpoint with a strictly longer exact prefix?
  for (std::size_t i = 0; i < bk.checkpoints.size(); ++i) {
    if (is_exact_prefix(bk.checkpoints[i].tokens, bk.checkpoints[i].cache_salt) &&
        bk.checkpoints[i].tokens.size() > best_len) {
      best_len = bk.checkpoints[i].tokens.size();
      best_ckpt = static_cast<int>(i);
    }
  }

  if (best_ckpt >= 0) {
    auto& ck = bk.checkpoints[best_ckpt];
    ck.last_used = ++bk.ckpt_clock;
    bk.cached_tokens = ck.tokens;
    bk.cache_salt = ck.cache_salt;
    bk.seq_len = static_cast<std::uint32_t>(ck.tokens.size());
    bk.rope_pos = ck.rope_pos;
    bk.fp8_valid_len = std::min(bk.fp8_valid_len, bk.seq_len);
    bk.quest_valid_len = std::min(bk.quest_valid_len, bk.seq_len);
#if GLITTER_HAS_CUDA
    cudaMemcpyAsync(bk.d_gdn_slab, ck.d_gdn_snapshot, bk.gdn_state_bytes, cudaMemcpyDeviceToDevice,
                    static_cast<cudaStream_t>(stream));
#endif
    dspark_.rewind_bank(bank, bk.seq_len);
  } else if (best_len == 0u) {
    bk.seq_len = 0u;
    bk.rope_pos = 0u;
    bk.fp8_valid_len = 0u;
    bk.quest_valid_len = 0u;
    bk.cached_tokens.clear();
    bk.cache_salt = std::string(cache_salt);
#if GLITTER_HAS_CUDA
    cudaMemsetAsync(bk.d_gdn_slab, 0, bk.gdn_state_bytes, static_cast<cudaStream_t>(stream));
#endif
    dspark_.reset_bank(bank);
  } else {
    bk.cache_salt = std::string(cache_salt);
    dspark_.rewind_bank(bank, bk.seq_len);
  }
}

bool MiniCpmoEngine::prefill_range(
    int bank, const std::vector<std::uint32_t>& ids, std::uint32_t start_idx, std::uint32_t count,
    std::uint32_t chunk_sz, bool need_last_logits, bool feed_dspark_ctx,
    const CanvasPos3D* canvas_pos, const void* mm_feats_bf16,
    const std::vector<std::int32_t>* h_mm_map, void* stream, const std::function<void()>& yield_cb,
    const std::function<bool()>& cancel_cb, std::string* err_out, bool force_dense_override,
    std::vector<TokenLogprob>* prompt_lps_out, std::uint32_t prompt_top_k, bool* has_prev_norm,
    std::vector<std::uint16_t>* prev_norm_bf16, float* last_lse_out) {
  if (count == 0u) return true;
#if !GLITTER_HAS_CUDA
  (void)bank;
  (void)ids;
  (void)start_idx;
  (void)chunk_sz;
  (void)need_last_logits;
  (void)feed_dspark_ctx;
  (void)canvas_pos;
  (void)mm_feats_bf16;
  (void)h_mm_map;
  (void)stream;
  (void)yield_cb;
  (void)cancel_cb;
  (void)force_dense_override;
  (void)prompt_lps_out;
  (void)prompt_top_k;
  (void)has_prev_norm;
  (void)prev_norm_bf16;
  (void)last_lse_out;
  if (err_out) *err_out = "MiniCpmoEngine prefill requires CUDA";
  return false;
#else
  auto& bk = banks_[bank];
  flush_pending_gdn_commit(bank, stream);
  if (bk.seq_len + count > bk.max_ctx) {
    if (err_out) *err_out = "MiniCpmoEngine prompt exceeds bank max_ctx";
    return false;
  }

  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t c_lim = std::clamp(chunk_sz, 64u, cfg_.prefill_chunk);
  const std::uint32_t total_end = static_cast<std::uint32_t>(ids.size());
  const std::uint32_t dspark_win_start =
      (total_end > MiniCpmoDsparkDrafter::kRingCap)
          ? (total_end - MiniCpmoDsparkDrafter::kRingCap)
          : 0u;
  // Exact Dense FP8 attention over the final `dense_tail` prompt tokens of any >16K sequence
  // so long-context queries / lookup keys attend losslessly across the full KV cache (~0.5% cost).
  static const std::uint32_t dense_tail_toks = []() -> std::uint32_t {
    const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_DENSE_TAIL");
    if (e && *e) return static_cast<std::uint32_t>(std::max(0, std::atoi(e)));
    return 512u;
  }();
  const std::uint32_t dense_tail_start =
      (total_end > 16384u && dense_tail_toks > 0u)
          ? (total_end - std::min(total_end, dense_tail_toks))
          : total_end;
  std::uint32_t done = 0u;

  while (done < count) {
    if (cancel_cb && cancel_cb()) return true;
    const std::uint32_t abs_pos = start_idx + done;
    std::uint32_t n = std::min(c_lim, count - done);
    if (!force_dense_prefill_ && !force_dense_override &&
        !use_bf16_attn_ && abs_pos < dense_tail_start && abs_pos + n > dense_tail_start) {
      n = dense_tail_start - abs_pos;
    }
    const std::uint32_t pos0 = bk.seq_len;
    const bool is_last_chunk = (done + n == count);
    const bool chunk_force_dense = force_dense_prefill_ || force_dense_override ||
                                   (abs_pos >= dense_tail_start);
    const bool capture_dspark_chunk =
        feed_dspark_ctx && dspark_.loaded() && (pos0 + n > dspark_win_start);

    // Inline mid-chunk near_end GDN checkpointing:
    // Saves exact GDN state + conv tail at `near_end` inside the GDN loop (~0.12 ms total)
    // without splitting the prefill chunk or launching a redundant tail MoE pass (~65-72 ms).
    PrefixCheckpoint* inline_ck = nullptr;
    std::uint32_t inline_ckpt_abs = 0u;
    std::uint32_t inline_ckpt_rel = 0u;
    bool inline_ckpt_at_end = false;
    if (allow_inline_near_end() && prompt_lps_out == nullptr && canvas_pos == nullptr &&
        abs_pos == pos0 && bk.rope_pos == pos0 && !bk.checkpoints.empty() && gdn_h_bf16_ &&
        total_end >= 512u && n >= 128u && total_end > pos0 + 96u) {
      const std::uint32_t align_m = ((pos0 & 63u) == 0u) ? 255u : 63u;
      const std::uint32_t cand = pos0 + (((total_end - 32u) - pos0) & ~align_m);
      if (cand >= 256u && cand > pos0 && cand <= pos0 + n && cand < total_end - 1u &&
          ((cand - pos0) & 63u) == 0u) {
        bool covered = false;
        for (const auto& ck : bk.checkpoints) {
          if (ck.cache_salt == bk.cache_salt && ck.tokens.size() == cand &&
              std::equal(ck.tokens.begin(), ck.tokens.end(), ids.begin())) {
            covered = true;
            break;
          }
        }
        if (!covered) {
          if (cand == pos0 + n) {
            inline_ckpt_at_end = true;
          } else {
            std::size_t best = 0u;
            std::uint64_t oldest = UINT64_MAX;
            for (std::size_t ci = 0u; ci < bk.checkpoints.size(); ++ci) {
              if (bk.checkpoints[ci].tokens.empty()) {
                best = ci;
                break;
              }
              if (bk.checkpoints[ci].last_used < oldest) {
                oldest = bk.checkpoints[ci].last_used;
                best = ci;
              }
            }
            inline_ck = &bk.checkpoints[best];
            inline_ckpt_abs = cand;
            inline_ckpt_rel = cand - pos0;
          }
        }
      }
    }

    cudaMemcpyAsync(d_tok_ids_, ids.data() + start_idx + done, n * 4u, cudaMemcpyHostToDevice, s);
    if (mm_feats_bf16 != nullptr && h_mm_map != nullptr &&
        h_mm_map->size() >= static_cast<std::size_t>(start_idx + done + n)) {
      cudaMemcpyAsync(d_mm_map_, h_mm_map->data() + start_idx + done, n * 4u,
                      cudaMemcpyHostToDevice, s);
      launch_embed_gather_multimodal(d_tok_ids_, embed_tokens_, mm_feats_bf16, d_mm_map_, d_hidden_,
                                     n, cfg_.hidden_size, cfg_.vocab_size, stream);
    } else {
      launch_embed_gather(d_tok_ids_, embed_tokens_, d_hidden_, n, cfg_.hidden_size,
                          cfg_.vocab_size, stream);
    }

    const std::uint32_t* d_pt = nullptr;
    const std::uint32_t* d_ph = nullptr;
    const std::uint32_t* d_pw = nullptr;
    if (canvas_pos != nullptr && canvas_pos->pos_t.size() >= start_idx + done + n) {
      cudaMemcpyAsync(d_pos_t_, canvas_pos->pos_t.data() + start_idx + done, n * 4u,
                      cudaMemcpyHostToDevice, s);
      cudaMemcpyAsync(d_pos_h_, canvas_pos->pos_h.data() + start_idx + done, n * 4u,
                      cudaMemcpyHostToDevice, s);
      cudaMemcpyAsync(d_pos_w_, canvas_pos->pos_w.data() + start_idx + done, n * 4u,
                      cudaMemcpyHostToDevice, s);
      d_pt = d_pos_t_;
      d_ph = d_pos_h_;
      d_pw = d_pos_w_;
    }

    const bool use_mx8_prefill = (prefill_mxfp8_ && gdn_h_bf16_ && n > 32u);
    const bool use_w4a4_dense = (cfg_.dense_is_nvfp4 && n > 32u);
    const bool use_fast_dense = use_w4a4_dense;
    const bool use_w4a4_moe = (n > 64u);
    // Fast 48-SM Split-K path for short 1D tails (e.g. n=1 exact-prompt warm replay at 262K!)
    const bool use_splitk_tail =
        !use_bf16_attn_ && (n <= kMaxVerifyK) && (pos0 >= 256u) && (d_pt == nullptr);
    if (use_splitk_tail) {
      if (bk.fp8_valid_len < pos0) {
        for (std::uint32_t fi = 0u; fi < kNumFullLayers; ++fi) {
          launch_attn_sync_fp8_kv(bk.d_k_cache[fi], bk.d_v_cache[fi], bk.fp8_layers[fi],
                                  bk.fp8_valid_len, pos0, cfg_.num_key_value_heads, stream);
        }
        bk.fp8_valid_len = pos0;
      }
      auto* hp_tail = static_cast<HostPinnedStepIo*>(h_pinned_io_);
      hp_tail->step_pos[0] = pos0;
      hp_tail->step_pos[1] = bk.rope_pos;
      cudaMemcpyAsync(d_step_pos_, hp_tail->step_pos, 2u * sizeof(std::uint32_t),
                      cudaMemcpyHostToDevice, s);
    }

    static const bool pf_prof = []() {
      const char* e = std::getenv("GLITTER_MINICPMO_PREFILL_PROFILE");
      return (e && std::strcmp(e, "1") == 0);
    }();
    double pt_emb = 0, pt_gdn_qkvz = 0, pt_gdn_op = 0, pt_gdn_o = 0;
    double pt_attn_qkv = 0, pt_attn_prep = 0, pt_attn_op = 0, pt_attn_o = 0;
    double pt_pnorm = 0, pt_router = 0, pt_sh = 0, pt_moe = 0, pt_nnorm = 0;
    cudaEvent_t pfe0 = nullptr, pfe1 = nullptr;
    if (pf_prof) {
      cudaEventCreate(&pfe0);
      cudaEventCreate(&pfe1);
    }
    auto pmark = [&](double& acc, auto&& fn) {
      if (!pf_prof) {
        fn();
        return;
      }
      cudaEventRecord(pfe0, s);
      fn();
      cudaEventRecord(pfe1, s);
      cudaEventSynchronize(pfe1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, pfe0, pfe1);
      acc += ms;
    };

    static const bool allow_ba_nvfp4 = []() -> bool {
      const char* e = std::getenv("GLITTER_MINICPMO_GDN_BA_NVFP4");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    static const bool allow_fp8_router = []() -> bool {
      const char* e = std::getenv("GLITTER_MINICPMO_FP8_ROUTER");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    static const bool allow_nvfp4_router = []() -> bool {
      const char* e = std::getenv("GLITTER_MINICPMO_NVFP4_ROUTER");
      return (e && std::strcmp(e, "1") == 0);
    }();
    static const bool allow_fused_sh_w4a4 = []() -> bool {
      const char* e = std::getenv("GLITTER_MINICPMO_FUSED_SH_W4A4");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    static const bool allow_attn_qfp8 = []() -> bool {
      const char* e = std::getenv("GLITTER_MINICPMO_ATTN_QFP8");
      return !(e && std::strcmp(e, "0") == 0);
    }();
    const bool use_ba_nvfp4 = allow_ba_nvfp4 && use_w4a4_dense &&
                              (cfg_.linear_head_dim == 128u) &&
                              (cfg_.linear_num_value_heads == 32u) &&
                              (cfg_.hidden_size % 64u == 0u);

    // Layer 0 input norm (+ pre-quantized MXFP8 or NVFP4 for cuBLASLt; skips 64 MB BF16 spill!)
    pmark(pt_emb, [&]() {
      if (use_mx8_prefill) {
        launch_rms_norm_offset_quant_mxfp8(d_hidden_, layers_[0].input_norm,
                                           use_ba_nvfp4 ? nullptr : d_normed_, d_act_fp4_,
                                           d_act_sf_swz_, n, cfg_.hidden_size, cfg_.rms_norm_eps,
                                           stream);
      } else if (use_w4a4_dense) {
        launch_residual_add_rms_norm_offset_quant_fp4(
            d_hidden_, nullptr, layers_[0].input_norm, use_ba_nvfp4 ? nullptr : d_normed_,
            d_act_fp4_, d_act_sf_swz_, n, cfg_.hidden_size, cfg_.rms_norm_eps, kW4A4ActInvG,
            stream);
      } else {
        launch_rms_norm_offset(d_hidden_, layers_[0].input_norm, d_normed_, n, cfg_.hidden_size,
                               cfg_.rms_norm_eps, stream);
      }
    });

    for (std::uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
      const auto& lw = layers_[l];
      const bool in_mx8 = use_mx8_prefill;
      const bool out_mx8 = use_mx8_prefill;
      const bool ba_nvfp4_l = use_ba_nvfp4 && (!in_mx8);
      const bool ba_mx8_l = use_ba_nvfp4 && in_mx8;
      const Nvfp4LinearView& w_gdn_qkvz = lw.gdn_qkvz;
      const Nvfp4LinearView& w_gdn_out = lw.gdn_out;
      const Nvfp4LinearView& w_attn_qkv = lw.attn_qkv;
      const Nvfp4LinearView& w_attn_o = lw.attn_o;
      const void* eff_gdn_ba_w = lw.gdn_ba_w;
      static const bool allow_fuse_beta = []() -> bool {
        const char* e = std::getenv("GLITTER_MINICPMO_FUSE_BETA");
        return !(e && std::strcmp(e, "0") == 0);
      }();
      static const bool allow_fa2_w16_gate = []() -> bool {
        const char* e = std::getenv("GLITTER_MINICPMO_FA2_W16");
        return !(e && std::strcmp(e, "0") == 0);
      }();
      static const bool allow_dense_stream = []() -> bool {
        const char* e = std::getenv("GLITTER_MINICPMO_DENSE_STREAM");
        return !(e && std::strcmp(e, "0") == 0);
      }();
      // Mode: 0 = row-major BF16, 1 = HM BF16 QKV + INT8-g16 Z, 2 = HM INT8-g16 all QKVZ,
      //       3 = Wave P6-7b 100% BIT-EXACT Head-Major BF16 QKVZ (default! zero quant drift!)
      static const int gdn_qkvz_mode = []() -> int {
        const char* ev2 = std::getenv("GLITTER_MINICPMO_GDN_V2");
        const char* esm = std::getenv("GLITTER_MINICPMO_GDN_SUPD_MODE");
        if (ev2 && std::strcmp(ev2, "0") == 0) return 0;
        if (esm && std::atoi(esm) != 0) return 0;
        const char* e = std::getenv("GLITTER_MINICPMO_GDN_QKVZ_I8");
        if (e && std::strcmp(e, "0") == 0) return 0;
        if (e && std::strcmp(e, "1") == 0) return 1;
        if (e && std::strcmp(e, "2") == 0) return 2;
        return 3;
      }();
      const bool fuse_out_resid = allow_fuse_beta && use_fast_dense;

      if (!lw.is_full) {
        // ── GDN Layer ──
        const bool can_hm =
            (gdn_qkvz_mode > 0) && use_fast_dense && gdn_h_bf16_ && (n >= 512u) &&
            (cfg_.linear_head_dim == 128u) && (cfg_.linear_num_key_heads == 16u) &&
            (cfg_.linear_num_value_heads == 32u) && (cfg_.hidden_size == 2048u) &&
            (in_mx8 ? (lw.gdn_qkvz.mx8_q != nullptr) : ((lw.gdn_qkvz.q != nullptr) && (lw.gdn_qkvz.s_swz != nullptr)));
        const bool use_hm_bf16 = can_hm && (!in_mx8) && (gdn_qkvz_mode == 3);
        const bool use_hm_zi8 = can_hm && (!in_mx8) && (gdn_qkvz_mode == 1);
        const bool use_hm_alli8 = can_hm && (!in_mx8) && (gdn_qkvz_mode == 2);
        void* hm_z_q = nullptr;
        void* hm_sc = nullptr;
        if (use_hm_bf16) {
          hm_z_q = d_proj_big_;  // Sentinel (`hm_z_q != nullptr && hm_sc == nullptr`) -> HM BF16!
        } else if (use_hm_zi8) {
          const std::size_t qkv_bytes =
              (static_cast<std::size_t>(n) * cfg_.gdn_conv_dim() * 2u + 255u) &
              ~static_cast<std::size_t>(255u);
          const std::size_t zq_bytes =
              (static_cast<std::size_t>(n) * cfg_.gdn_val_dim() + 255u) &
              ~static_cast<std::size_t>(255u);
          hm_z_q = static_cast<std::uint8_t*>(d_proj_big_) + qkv_bytes;
          hm_sc = static_cast<std::uint8_t*>(d_proj_big_) + qkv_bytes + zq_bytes;
        } else if (use_hm_alli8) {
          const std::size_t qkvz_sc_off =
              (static_cast<std::size_t>(n) * (cfg_.gdn_conv_dim() + cfg_.gdn_val_dim()) + 255u) &
              ~static_cast<std::size_t>(255u);
          hm_sc = static_cast<std::uint8_t*>(d_proj_big_) + qkvz_sc_off;
        }
        pmark(pt_gdn_qkvz, [&]() {
          if (in_mx8) {
            launch_cublaslt_mxfp8_gemm(d_act_fp4_, d_act_sf_swz_, lw.gdn_qkvz.mx8_q,
                                       lw.gdn_qkvz.mx8_sc_swz, d_proj_big_, n, lw.gdn_qkvz.N,
                                       lw.gdn_qkvz.K, stream, 0.0f, nullptr);
          } else if (use_hm_bf16) {
            launch_gdn_qkvz_w4a4_hm_qkv_bf16_z_i8(
                d_act_fp4_, d_act_sf_swz_, kW4A4ActG, w_gdn_qkvz, d_proj_big_, nullptr, nullptr,
                n, (cfg_.gdn_conv_dim() + cfg_.gdn_val_dim()) >> 7, stream);
          } else if (use_hm_zi8) {
            launch_gdn_qkvz_w4a4_hm_qkv_bf16_z_i8(
                d_act_fp4_, d_act_sf_swz_, kW4A4ActG, w_gdn_qkvz, d_proj_big_, hm_z_q, hm_sc, n,
                cfg_.gdn_conv_dim() >> 7, stream);
          } else if (use_hm_alli8) {
            launch_gdn_qkvz_w4a4_hm_i8(d_act_fp4_, d_act_sf_swz_, kW4A4ActG, w_gdn_qkvz,
                                       d_proj_big_, hm_sc, n, stream);
          } else if (allow_dense_stream && use_w4a4_dense && n >= 1024u &&
                     lw.gdn_qkvz.q != nullptr && lw.gdn_qkvz.s_swz != nullptr &&
                     (lw.gdn_qkvz.N % 128u == 0u) && (lw.gdn_qkvz.K % 128u == 0u)) {
            launch_dense_w4a4_streaming_bf16(d_act_fp4_, d_act_sf_swz_, kW4A4ActG, w_gdn_qkvz,
                                             d_proj_big_, n, false, stream);
          } else {
            launch_dense_linear(d_normed_, use_w4a4_dense ? d_act_fp4_ : nullptr,
                                use_w4a4_dense ? d_act_sf_swz_ : nullptr, kW4A4ActG, w_gdn_qkvz,
                                d_proj_big_, n, d_aux_fp4_, d_aux_sf_swz_, stream);
          }
        });
        pmark(pt_gdn_op, [&]() {
          launch_gdn_prefill(
              bk.d_gdn_h[lw.gdn_idx], gdn_h_bf16_, d_gdn_h_f32_tmp_, bk.d_gdn_conv[lw.gdn_idx],
              d_proj_big_, d_qkv_conv_, lw.gdn_conv_w, d_normed_, eff_gdn_ba_w, lw.gdn_a_log,
              lw.gdn_dt_bias, d_gdn_gates_, d_z_or_q_, lw.gdn_norm_w, d_gdn_raw_or_gate_,
              use_fast_dense ? nullptr : d_attn_o_raw_, use_fast_dense ? d_aux_fp4_ : nullptr,
              use_fast_dense ? d_aux_sf_swz_ : nullptr, kW4A4ActInvG, n, cfg_.linear_num_key_heads,
              cfg_.linear_num_value_heads, cfg_.hidden_size, cfg_.linear_head_dim, cfg_.rms_norm_eps,
              cfg_.rms_norm_eps, stream, (ba_nvfp4_l || ba_mx8_l) ? d_act_fp4_ : nullptr,
              (ba_nvfp4_l || ba_mx8_l) ? d_act_sf_swz_ : nullptr, kW4A4ActG, hm_sc, hm_z_q, out_mx8,
              ba_mx8_l,
              (inline_ck && hm_sc == nullptr)
                  ? static_cast<void*>(static_cast<std::uint8_t*>(inline_ck->d_gdn_snapshot) +
                                       (static_cast<std::uint8_t*>(bk.d_gdn_h[lw.gdn_idx]) -
                                        static_cast<std::uint8_t*>(bk.d_gdn_slab)))
                  : nullptr,
              (inline_ck && hm_sc == nullptr)
                  ? reinterpret_cast<float*>(
                        static_cast<std::uint8_t*>(inline_ck->d_gdn_snapshot) +
                        (reinterpret_cast<std::uint8_t*>(bk.d_gdn_conv[lw.gdn_idx]) -
                         static_cast<std::uint8_t*>(bk.d_gdn_slab)))
                  : nullptr,
              (inline_ck && hm_sc == nullptr) ? inline_ckpt_rel : 0u);
        });
        pmark(pt_gdn_o, [&]() {
          if (out_mx8) {
            launch_cublaslt_mxfp8_gemm(d_aux_fp4_, d_aux_sf_swz_, lw.gdn_out.mx8_q,
                                       lw.gdn_out.mx8_sc_swz,
                                       fuse_out_resid ? d_hidden_ : d_sub_out_, n, lw.gdn_out.N,
                                       lw.gdn_out.K, stream, fuse_out_resid ? 1.0f : 0.0f,
                                       fuse_out_resid ? d_sub_out_ : nullptr);
          } else if (allow_dense_stream && use_w4a4_dense && n >= 2048u && lw.gdn_out.q != nullptr &&
              lw.gdn_out.s_swz != nullptr && (lw.gdn_out.N % 128u == 0u) &&
              (lw.gdn_out.K % 128u == 0u)) {
            launch_dense_w4a4_streaming_bf16(d_aux_fp4_, d_aux_sf_swz_, kW4A4ActG, w_gdn_out,
                                             fuse_out_resid ? d_hidden_ : d_sub_out_, n,
                                             fuse_out_resid, stream);
          } else {
            launch_dense_linear(d_attn_o_raw_, use_w4a4_dense ? d_aux_fp4_ : nullptr,
                                use_w4a4_dense ? d_aux_sf_swz_ : nullptr, kW4A4ActG, w_gdn_out,
                                fuse_out_resid ? d_hidden_ : d_sub_out_, n, d_act_fp4_, d_act_sf_swz_,
                                stream, fuse_out_resid ? 1.0f : 0.0f,
                                fuse_out_resid ? d_sub_out_ : nullptr);
          }
        });
      } else {
        // ── Gated Full Attention Layer ──
        const bool use_fp8_fa2 = !use_bf16_attn_ && (pos0 + n > 64u);
        const bool zero_copy_gate = allow_fa2_w16_gate && use_fp8_fa2 && use_fast_dense &&
                                    (n >= 64u);
        const bool use_qfp8 = allow_attn_qfp8 && zero_copy_gate && (cfg_.attn_head_dim == 256u);
        auto* q_fp8_ptr = use_qfp8 ? static_cast<std::uint8_t*>(d_z_or_q_) : nullptr;
        auto* q_sc_ptr =
            use_qfp8
                ? reinterpret_cast<float*>(q_fp8_ptr + static_cast<std::size_t>(n) * cfg_.attn_q_dim())
                : nullptr;
        pmark(pt_attn_qkv, [&]() {
          if (in_mx8) {
            launch_cublaslt_mxfp8_gemm(d_act_fp4_, d_act_sf_swz_, lw.attn_qkv.mx8_q,
                                       lw.attn_qkv.mx8_sc_swz, d_proj_big_, n, lw.attn_qkv.N,
                                       lw.attn_qkv.K, stream, 0.0f, nullptr);
          } else if (allow_dense_stream && use_w4a4_dense && n >= 1024u && lw.attn_qkv.q != nullptr &&
              lw.attn_qkv.s_swz != nullptr && (lw.attn_qkv.N % 128u == 0u) &&
              (lw.attn_qkv.K % 128u == 0u)) {
            launch_dense_w4a4_streaming_bf16(d_act_fp4_, d_act_sf_swz_, kW4A4ActG, w_attn_qkv,
                                             d_proj_big_, n, false, stream);
          } else {
            launch_dense_linear(d_normed_, use_w4a4_dense ? d_act_fp4_ : nullptr,
                                use_w4a4_dense ? d_act_sf_swz_ : nullptr, kW4A4ActG, w_attn_qkv,
                                d_proj_big_, n, d_aux_fp4_, d_aux_sf_swz_, stream);
          }
        });
        pmark(pt_attn_prep, [&]() {
          if (use_splitk_tail) {
            const AttnFp8BankLayerView* fp8_opt =
                (bk.fp8_layers[lw.full_idx].k_fp8 != nullptr) ? &bk.fp8_layers[lw.full_idx]
                                                              : nullptr;
            launch_attn_qkv_norm_mrope_cache(
                d_proj_big_, lw.attn_q_norm, lw.attn_k_norm, nullptr, nullptr, nullptr, 0u,
                d_step_pos_, d_z_or_q_, d_gdn_raw_or_gate_, bk.d_k_cache[lw.full_idx],
                bk.d_v_cache[lw.full_idx], n, cfg_.num_attention_heads, cfg_.num_key_value_heads,
                cfg_.attn_head_dim, cfg_.attn_rotary_dim, cfg_.rope_theta, cfg_.rms_norm_eps,
                stream, fp8_opt);
          } else {
            launch_attn_qkv_norm_mrope_cache(
                d_proj_big_, lw.attn_q_norm, lw.attn_k_norm, d_pt, d_ph, d_pw, pos0, nullptr,
                use_qfp8 ? nullptr : d_z_or_q_, zero_copy_gate ? nullptr : d_gdn_raw_or_gate_,
                bk.d_k_cache[lw.full_idx], bk.d_v_cache[lw.full_idx], n, cfg_.num_attention_heads,
                cfg_.num_key_value_heads, cfg_.attn_head_dim, cfg_.attn_rotary_dim,
                cfg_.rope_theta, cfg_.rms_norm_eps, stream, nullptr, q_fp8_ptr, q_sc_ptr);
          }
        });
        pmark(pt_attn_op, [&]() {
          if (use_splitk_tail && bk.fp8_layers[lw.full_idx].k_fp8 != nullptr) {
            launch_attn_decode_gqa8_fp8_splitk(
                d_z_or_q_, bk.fp8_layers[lw.full_idx], d_gdn_raw_or_gate_, d_attn_o_raw_,
                d_split_o_, d_split_ml_, d_decode_blk_scores_, d_decode_head_max_,
                d_attn_blk_lists_, d_attn_blk_counts_, d_attn_blk_mc_weight_, kMaxSparseSelBlks, n,
                d_step_pos_, cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.attn_head_dim,
                kMaxAttnSplits, chunk_force_dense, stream);
          } else if (use_fp8_fa2) {
            const void* gate_ptr =
                zero_copy_gate
                    ? static_cast<const void*>(static_cast<const std::uint8_t*>(d_proj_big_) +
                                               static_cast<std::size_t>(cfg_.attn_head_dim) * 2u)
                    : d_gdn_raw_or_gate_;
            const std::uint32_t g_tok_st =
                zero_copy_gate ? (2u * cfg_.num_attention_heads + 2u * cfg_.num_key_value_heads) *
                                     cfg_.attn_head_dim
                               : 0u;
            const std::uint32_t g_hd_st = zero_copy_gate ? (2u * cfg_.attn_head_dim) : 0u;
            static const std::uint32_t smq2_dense_mask = []() -> std::uint32_t {
              const char* e = std::getenv("GLITTER_MINICPMO_SMQ2_DENSE_LAYERS");
              if (!e || !*e) return 0x030u;  // Default: retrieval layers L4 & L5 Exact Dense FP8
              if (e[0] == '0' && (e[1] == 'x' || e[1] == 'X')) {
                return static_cast<std::uint32_t>(std::strtoul(e, nullptr, 16));
              }
              const int n_first = std::max(0, std::atoi(e));
              return (n_first >= 32) ? 0xFFFFFFFFu : ((1u << n_first) - 1u);
            }();
            const bool layer_force_dense =
                chunk_force_dense || (((smq2_dense_mask >> lw.full_idx) & 1u) != 0u);
            launch_attn_prefill_fp8_tc(
                d_z_or_q_, bk.d_k_cache[lw.full_idx], bk.d_v_cache[lw.full_idx], gate_ptr,
                use_fast_dense ? nullptr : d_attn_o_raw_, use_fast_dense ? d_aux_fp4_ : nullptr,
                use_fast_dense ? d_aux_sf_swz_ : nullptr, kW4A4ActInvG,
                bk.fp8_layers[lw.full_idx], bk.fp8_valid_len, d_attn_blk_lists_, d_attn_blk_counts_,
                d_attn_blk_mc_weight_, kMaxSparseSelBlks, d_proj_big_, n, pos0,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.attn_head_dim,
                layer_force_dense, stream, g_tok_st, g_hd_st, q_fp8_ptr, q_sc_ptr,
                out_mx8, bk.quest_valid_len);
          } else {
            const bool bf_attn_fp4 = use_w4a4_dense && (!out_mx8);
            launch_attn_prefill_bf16_tc(
                d_z_or_q_, bk.d_k_cache[lw.full_idx], bk.d_v_cache[lw.full_idx], d_gdn_raw_or_gate_,
                bf_attn_fp4 ? nullptr : d_attn_o_raw_, bf_attn_fp4 ? d_aux_fp4_ : nullptr,
                bf_attn_fp4 ? d_aux_sf_swz_ : nullptr, kW4A4ActInvG, d_proj_big_, n, pos0,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.attn_head_dim, stream);
            if (out_mx8) {
              launch_quant_bf16_to_mxfp8(d_attn_o_raw_, d_aux_fp4_, d_aux_sf_swz_, n,
                                         cfg_.attn_q_dim(), stream);
            }
          }
        });
        pmark(pt_attn_o, [&]() {
          if (out_mx8) {
            launch_cublaslt_mxfp8_gemm(d_aux_fp4_, d_aux_sf_swz_, lw.attn_o.mx8_q,
                                       lw.attn_o.mx8_sc_swz,
                                       fuse_out_resid ? d_hidden_ : d_sub_out_, n, lw.attn_o.N,
                                       lw.attn_o.K, stream, fuse_out_resid ? 1.0f : 0.0f,
                                       fuse_out_resid ? d_sub_out_ : nullptr);
          } else if (allow_dense_stream && use_w4a4_dense && n >= 2048u && lw.attn_o.q != nullptr &&
              lw.attn_o.s_swz != nullptr && (lw.attn_o.N % 128u == 0u) &&
              (lw.attn_o.K % 128u == 0u)) {
            launch_dense_w4a4_streaming_bf16(d_aux_fp4_, d_aux_sf_swz_, kW4A4ActG, w_attn_o,
                                             fuse_out_resid ? d_hidden_ : d_sub_out_, n,
                                             fuse_out_resid, stream);
          } else {
            launch_dense_linear(d_attn_o_raw_, use_w4a4_dense ? d_aux_fp4_ : nullptr,
                                use_w4a4_dense ? d_aux_sf_swz_ : nullptr, kW4A4ActG, w_attn_o,
                                fuse_out_resid ? d_hidden_ : d_sub_out_, n, d_act_fp4_, d_act_sf_swz_,
                                stream, fuse_out_resid ? 1.0f : 0.0f,
                                fuse_out_resid ? d_sub_out_ : nullptr);
          }
        });
      }

      // Fused residual add (skipped when fused into cuBLASLt beta=1.0!) + post-attn RMSNorm + FP4
      static const bool allow_fused_router = []() -> bool {
        const char* e = std::getenv("GLITTER_MINICPMO_FUSED_ROUTER");
        return !(e && std::strcmp(e, "0") == 0);
      }();
      const bool use_fused_router = allow_fused_router && (n >= 64u) &&
                                    (cfg_.num_experts == 256u) && (cfg_.hidden_size == 2048u) &&
                                    (cfg_.num_experts_per_tok == 8u);
      const bool use_mx8_sh = (use_mx8_prefill && use_w4a4_moe &&
                               lw.moe_sh_gate_up.mx8_q != nullptr &&
                               lw.moe_sh_down.mx8_q != nullptr);
      const bool reuse_act_for_moe = (use_fast_dense && use_w4a4_moe);
      const bool fuse_sh_scale = use_fused_router && use_fast_dense && use_w4a4_moe &&
                                 (lw.moe_sh_gate_w != nullptr);
      const bool use_nvfp4_router = allow_nvfp4_router && fuse_sh_scale &&
                                    (lw.moe_router_fp4_q != nullptr) &&
                                    (lw.moe_router_fp4_s != nullptr) &&
                                    (lw.moe_router_fp4_s2 != nullptr);
      const bool use_fp8_router = (!use_nvfp4_router) && allow_fp8_router && fuse_sh_scale &&
                                  (lw.moe_router_fp8 != nullptr) && (lw.moe_router_sc != nullptr);
      const bool skip_pnorm_bf16 = use_nvfp4_router || use_fp8_router;
      static const bool allow_sh_int8 = []() -> bool {
        const char* e = std::getenv("GLITTER_MINICPMO_SH_DOWN_INT8");
        return !(e && std::strcmp(e, "0") == 0);
      }();
      const bool use_fused_sh = (!use_mx8_sh) && allow_fused_sh_w4a4 && use_w4a4_moe &&
                                reuse_act_for_moe && fuse_sh_scale && (n >= 256u) &&
                                (cfg_.hidden_size == 2048u) &&
                                (cfg_.shared_expert_intermediate_size == 512u) &&
                                (lw.moe_sh_gate.q != nullptr) && (lw.moe_sh_up.q != nullptr) &&
                                (lw.moe_sh_down.q != nullptr);
      const bool use_mx8_sh_int8 =
          allow_sh_int8 && use_mx8_sh && fuse_sh_scale &&
          moe_prefill_uses_int6_g16(n, cfg_.hidden_size, cfg_.moe_intermediate_size);
      const bool use_sh_int8 =
          allow_sh_int8 && (use_fused_sh || use_mx8_sh_int8) &&
          moe_prefill_uses_int6_g16(n, cfg_.hidden_size, cfg_.moe_intermediate_size);
      void* pnorm_bf16_dst = skip_pnorm_bf16 ? nullptr : d_normed_;
      pmark(pt_pnorm, [&]() {
        if (use_fast_dense && use_w4a4_moe) {
          launch_residual_add_rms_norm_offset_quant_fp4(
              d_hidden_, fuse_out_resid ? nullptr : d_sub_out_, lw.post_attn_norm,
              pnorm_bf16_dst, d_act_fp4_,
              (use_fused_sh || use_mx8_sh) ? nullptr : d_act_sf_swz_, n, cfg_.hidden_size,
              cfg_.rms_norm_eps, kW4A4ActInvG, stream, reuse_act_for_moe ? d_moe_a_sc_ : nullptr,
              fuse_sh_scale ? lw.moe_sh_gate_w : nullptr,
              fuse_sh_scale ? d_router_logits_ : nullptr,
              use_fp8_router ? static_cast<std::uint8_t*>(d_normed_) : nullptr,
              use_fp8_router ? (d_router_logits_ + n) : nullptr,
              use_mx8_sh ? d_aux_fp4_ : nullptr,
              use_mx8_sh ? d_aux_sf_swz_ : nullptr);
        } else if (use_w4a4_dense) {
          launch_residual_add_rms_norm_offset_quant_fp4(
              d_hidden_, fuse_out_resid ? nullptr : d_sub_out_, lw.post_attn_norm,
              skip_pnorm_bf16 ? nullptr : d_normed_, d_act_fp4_, d_act_sf_swz_, n,
              cfg_.hidden_size, cfg_.rms_norm_eps, kW4A4ActInvG, stream);
        } else {
          launch_residual_add_rms_norm_offset(d_hidden_, fuse_out_resid ? nullptr : d_sub_out_,
                                              lw.post_attn_norm, d_normed_, n, cfg_.hidden_size,
                                              cfg_.rms_norm_eps, stream);
        }
      });

      // Router + Top-8 (SM121 NVFP4 472-TFLOPS or FP8 254-TFLOPS or BF16 TC + warp softmax/top-8!)
      pmark(pt_router, [&]() {
        if (use_nvfp4_router) {
          launch_moe_router_fused_nvfp4_prefill(d_act_fp4_, d_moe_a_sc_, lw.moe_router_fp4_q,
                                                lw.moe_router_fp4_s, lw.moe_router_fp4_s2,
                                                kW4A4ActG, d_topk_ids_, d_topk_weights_, n, stream);
        } else if (use_fp8_router) {
          launch_moe_router_fused_fp8_prefill(
              static_cast<const std::uint8_t*>(d_normed_), d_router_logits_ + n, lw.moe_router_fp8,
              lw.moe_router_sc, d_topk_ids_, d_topk_weights_, n, stream);
        } else if (use_fused_router) {
          launch_moe_router_fused_prefill(d_normed_, lw.moe_router, d_topk_ids_, d_topk_weights_, n,
                                          stream);
        } else {
          launch_bf16_linear_f32(d_normed_, lw.moe_router, d_router_logits_, n, cfg_.num_experts,
                                 cfg_.hidden_size, stream);
          launch_moe_router_softmax_topk(d_router_logits_, d_topk_ids_, d_topk_weights_, n,
                                         cfg_.num_experts, cfg_.num_experts_per_tok, stream);
        }
      });

      const int tap_slot =
          capture_dspark_chunk ? MiniCpmoDsparkDrafter::tap_slot_for_layer(l) : -1;
      const void* next_nw = (l + 1u < cfg_.num_hidden_layers) ? layers_[l + 1u].input_norm : nullptr;
      const bool next_is_full =
          (l + 1u < cfg_.num_hidden_layers) ? layers_[l + 1u].is_full : false;

      if (use_w4a4_moe) {
        // Shared expert: Wave P6-5 INT8-g16 (7-bit mantissa) or BF16 W4A4 (inline scale!)
        pmark(pt_sh, [&]() {
          if (use_mx8_sh) {
            launch_cublaslt_mxfp8_gemm(d_aux_fp4_, d_aux_sf_swz_, lw.moe_sh_gate_up.mx8_q,
                                       lw.moe_sh_gate_up.mx8_sc_swz, d_sh_gate_, n,
                                       lw.moe_sh_gate_up.N, lw.moe_sh_gate_up.K, stream, 0.0f,
                                       nullptr);
            if (use_mx8_sh_int8) {
              launch_silu_mul_packed_quant_mxfp8_lin(d_sh_gate_, d_aux_fp4_, d_aux_sf_swz_, n,
                                                     cfg_.shared_expert_intermediate_size, stream);
              launch_moe_sh_down_mxfp8_int8_g16(d_aux_fp4_, d_aux_sf_swz_, lw.moe_sh_down,
                                                d_router_logits_, d_sh_out_, n, stream);
            } else {
              launch_silu_mul_packed_quant_mxfp8_swz(d_sh_gate_, d_aux_fp4_, d_aux_sf_swz_, n,
                                                     cfg_.shared_expert_intermediate_size, stream);
              launch_cublaslt_mxfp8_gemm(d_aux_fp4_, d_aux_sf_swz_, lw.moe_sh_down.mx8_q,
                                         lw.moe_sh_down.mx8_sc_swz, d_sh_out_, n, lw.moe_sh_down.N,
                                         lw.moe_sh_down.K, stream, 0.0f, nullptr);
            }
          } else if (use_fused_sh) {
            launch_moe_shared_prefill_w4a4_bf16(d_act_fp4_, d_moe_a_sc_, kW4A4ActG, kW4A4ActInvG,
                                                lw.moe_sh_gate, lw.moe_sh_up, lw.moe_sh_down,
                                                d_router_logits_, d_aux_fp4_, d_aux_sf_swz_,
                                                d_sh_out_, n, stream, use_sh_int8);
          } else if (lw.moe_sh_gate_up.q != nullptr && use_w4a4_dense) {
            launch_dense_linear(d_normed_, d_act_fp4_, d_act_sf_swz_, kW4A4ActG, lw.moe_sh_gate_up,
                                d_sh_gate_, n, d_aux_fp4_, d_aux_sf_swz_, stream);
            launch_silu_mul_packed_quant_fp4(d_sh_gate_, d_aux_fp4_, d_aux_sf_swz_, n,
                                             cfg_.shared_expert_intermediate_size,
                                             lw.moe_sh_scale_g, lw.moe_sh_scale_u, kW4A4ActInvG,
                                             stream);
            launch_dense_linear(nullptr, d_aux_fp4_, d_aux_sf_swz_, kW4A4ActG, lw.moe_sh_down,
                                d_sh_out_, n, nullptr, nullptr, stream);
          } else {
            launch_dense_linear(d_normed_, use_w4a4_dense ? d_act_fp4_ : nullptr,
                                use_w4a4_dense ? d_act_sf_swz_ : nullptr, kW4A4ActG, lw.moe_sh_gate,
                                d_sh_gate_, n, d_aux_fp4_, d_aux_sf_swz_, stream);
            launch_dense_linear(d_normed_, use_w4a4_dense ? d_act_fp4_ : nullptr,
                                use_w4a4_dense ? d_act_sf_swz_ : nullptr, kW4A4ActG, lw.moe_sh_up,
                                d_sh_up_, n, d_aux_fp4_, d_aux_sf_swz_, stream);
            launch_silu_mul_quant_fp4(d_sh_gate_, d_sh_up_, d_aux_fp4_, d_aux_sf_swz_, n,
                                      cfg_.shared_expert_intermediate_size, kW4A4ActInvG, stream);
            launch_dense_linear(nullptr, d_aux_fp4_, d_aux_sf_swz_, kW4A4ActG, lw.moe_sh_down,
                                d_sh_out_, n, nullptr, nullptr, stream);
          }
        });

        // Routed 256E top-8 MoE via compact heavy-first SM121 W4A4 + super-fused
        // unpermute/shared-blend/residual-add/DSpark-tap/next-layer-norm-quant epilogue!
        pmark(pt_moe, [&]() {
          const bool next_in_mx8 = (next_nw != nullptr) && use_mx8_prefill;
          void* next_norm_dst =
              (next_nw != nullptr && !(use_w4a4_dense && (next_is_full || use_ba_nvfp4)))
                  ? d_normed_
                  : nullptr;
          launch_moe_prefill_w4a4(
              use_mx8_sh ? pnorm_bf16_dst : d_normed_, d_topk_ids_, d_topk_weights_, d_sh_out_,
              lw.moe_sh_gate_w, lw.moe_routed, d_sub_out_,
              reuse_act_for_moe ? d_act_fp4_ : d_moe_a_q_, d_moe_a_sc_, d_moe_act_q_, d_moe_act_sc_,
              d_moe_down_out_, d_moe_offsets_, d_moe_sorted_tok_, d_moe_tok_to_perm_, n,
              cfg_.num_experts, cfg_.num_experts_per_tok, cfg_.hidden_size,
              cfg_.moe_intermediate_size, stream, reuse_act_for_moe, d_moe_tile_desc_,
              d_moe_tile_cnt_, d_hidden_, (tap_slot >= 0) ? d_dspark_taps_ : nullptr,
              (tap_slot >= 0) ? static_cast<std::uint32_t>(tap_slot) : 0u,
              MiniCpmoDsparkDrafter::kNumTaps, next_nw, next_norm_dst,
              (next_nw != nullptr && use_fast_dense) ? d_act_fp4_ : nullptr,
              (next_nw != nullptr && use_fast_dense) ? d_act_sf_swz_ : nullptr, cfg_.rms_norm_eps,
              kW4A4ActInvG, fuse_sh_scale ? d_router_logits_ : nullptr,
              use_fused_sh || use_mx8_sh_int8, use_sh_int8, nullptr, next_in_mx8);
        });
      } else {
        // Short chunk (n <= 64): persistent TC3 fuses routed + shared + resid + tap + next norm!
        launch_moe_decode_tc3_fused(
            d_normed_, d_topk_ids_, d_topk_weights_, lw.moe_routed, lw.moe_sh_gate, lw.moe_sh_up,
            lw.moe_sh_down, lw.moe_sh_gate_w, d_tc3_ws_, d_tc3_act_, d_moe_down_out_, d_sh_out_,
            d_hidden_, (tap_slot >= 0) ? d_sub_out_ : nullptr, next_nw, d_normed_, n,
            cfg_.num_experts_per_tok, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
        if (tap_slot >= 0) {
          launch_dspark_tap_pack(d_sub_out_, d_dspark_taps_, n, cfg_.hidden_size,
                                 static_cast<std::uint32_t>(tap_slot),
                                 MiniCpmoDsparkDrafter::kNumTaps, stream);
        }
        if (next_nw != nullptr && use_mx8_prefill) {
          launch_quant_bf16_to_mxfp8(d_normed_, d_act_fp4_, d_act_sf_swz_, n, cfg_.hidden_size,
                                     stream);
        } else if (next_nw != nullptr && use_w4a4_dense) {
          launch_quant_fp4_swz_tiled(d_normed_, d_act_fp4_, d_act_sf_swz_, n, cfg_.hidden_size,
                                     kW4A4ActInvG, stream);
        }
      }
    }
    if (pf_prof) {
      cudaEventDestroy(pfe0);
      cudaEventDestroy(pfe1);
      const double tot = pt_emb + pt_gdn_qkvz + pt_gdn_op + pt_gdn_o + pt_attn_qkv + pt_attn_prep +
                         pt_attn_op + pt_attn_o + pt_pnorm + pt_router + pt_sh + pt_moe + pt_nnorm;
      std::fprintf(stderr,
                   "[PF pos0=%u n=%u] tot=%.2fms (%.0f tok/s) | emb=%.2f | gdn: qkvz=%.2f op=%.2f "
                   "o=%.2f | attn: qkv=%.2f prep=%.2f op=%.2f o=%.2f | pnorm=%.2f rtr=%.2f "
                   "sh=%.2f moe=%.2f nnorm=%.2f\n",
                   pos0, n, tot, (tot > 0.0 ? n * 1000.0 / tot : 0.0), pt_emb, pt_gdn_qkvz,
                   pt_gdn_op, pt_gdn_o, pt_attn_qkv, pt_attn_prep, pt_attn_op, pt_attn_o, pt_pnorm,
                   pt_router, pt_sh, pt_moe, pt_nnorm);
    }

    if (capture_dspark_chunk) {
      const std::uint32_t skip = (pos0 < dspark_win_start) ? (dspark_win_start - pos0) : 0u;
      const std::uint32_t keep = n - skip;
      const void* taps_ptr =
          static_cast<const std::uint8_t*>(d_dspark_taps_) +
          static_cast<std::size_t>(skip) * MiniCpmoDsparkDrafter::kNumTaps * cfg_.hidden_size * 2u;
      if (!dspark_.append_context(bank, taps_ptr, keep, pos0 + skip, stream, err_out)) return false;
    }

    if (prompt_lps_out != nullptr) {
      auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);
      if (pos0 == 0u && prompt_lps_out->empty()) {
        prompt_lps_out->push_back(TokenLogprob{ids[0], false, 0.0f, 1u, {}});
      }
      launch_rms_norm_offset(d_hidden_, final_norm_, d_normed_, n, cfg_.hidden_size,
                             cfg_.rms_norm_eps, stream);

      const std::uint32_t V = cfg_.vocab_size;
      const std::uint32_t H = cfg_.hidden_size;
      const bool want_topk = (prompt_top_k > 0u);
      const bool proj_fits_32 = (static_cast<std::size_t>(cfg_.prefill_chunk) * 12288u >=
                                 32u * static_cast<std::size_t>(V));
      const std::uint32_t B_max = want_topk ? kMaxVerifyK : (proj_fits_32 ? 32u : kMaxVerifyK);
      void* lp_logits_buf = (B_max > kMaxVerifyK) ? d_proj_big_ : d_logits_;

      auto score_batch = [&](const void* normed_ptr, const std::uint32_t* tgt_ids,
                             std::uint32_t B) {
        if (B == 0u) return;
        std::memcpy(hp->lp_targets, tgt_ids, B * sizeof(std::uint32_t));
        cudaMemcpyAsync(d_logprob_targets_, hp->lp_targets, B * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice, s);
        if (cfg_.lm_head_is_fp8) {
          launch_fp8_linear(normed_ptr, static_cast<const std::uint8_t*>(lm_head_w_),
                            lm_head_row_scales_, lp_logits_buf, B, V, H, stream);
        } else {
          launch_bf16_linear(normed_ptr, lm_head_w_, lp_logits_buf, B, V, H, stream);
        }
        launch_exact_logprobs_bf16(lp_logits_buf, d_logprob_targets_, d_logprob_rows_, B, V,
                                   stream);
        if (want_topk) {
          hp->suppress_tok[0] = 0xFFFFFFFFu;
          cudaMemcpyAsync(d_suppress_tok_, &hp->suppress_tok[0], 4u, cudaMemcpyHostToDevice, s);
          launch_gpu_topk_multi_devsuppress(lp_logits_buf, d_topk_scratch_, d_topk_out_, B, V,
                                            kTopKCap, d_suppress_tok_, stream, false);
          cudaMemcpyAsync(hp->topk, d_topk_out_, B * kTopKCap * sizeof(TopKEntry),
                          cudaMemcpyDeviceToHost, s);
        }
        cudaMemcpyAsync(hp->lp_rows, d_logprob_rows_, B * sizeof(ExactLogprobRow),
                        cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        for (std::uint32_t r = 0u; r < B; ++r) {
          TokenLogprob tlp;
          tlp.token_id = tgt_ids[r];
          tlp.has_logprob = true;
          tlp.logprob = hp->lp_rows[r].target_logprob;
          tlp.rank = hp->lp_rows[r].target_rank;
          if (want_topk) {
            const std::uint32_t lim = std::min<std::uint32_t>(prompt_top_k, kTopKCap);
            const TopKEntry* row = hp->topk + static_cast<std::size_t>(r) * kTopKCap;
            tlp.top_logprobs.reserve(lim);
            for (std::uint32_t k = 0u; k < lim; ++k) {
              if (row[k].idx < V) {
                tlp.top_logprobs.emplace_back(row[k].idx,
                                              std::min(0.0f, row[k].val - hp->lp_rows[r].lse));
              }
            }
          }
          prompt_lps_out->push_back(std::move(tlp));
        }
      };

      // Score chunk-boundary token using the previous chunk's saved final normed hidden state.
      if (has_prev_norm != nullptr && *has_prev_norm && prev_norm_bf16 != nullptr &&
          prev_norm_bf16->size() == H) {
        cudaMemcpyAsync(d_prev_norm_row_, prev_norm_bf16->data(),
                        static_cast<std::size_t>(H) * 2u, cudaMemcpyHostToDevice, s);
        const std::uint32_t boundary_tgt = ids[abs_pos];
        score_batch(d_prev_norm_row_, &boundary_tgt, 1u);
      }

      // Score all internal pairs `(j -> j+1)` within this chunk in O(1)-VRAM micro-batches.
      for (std::uint32_t j0 = 0u; j0 + 1u < n; j0 += B_max) {
        const std::uint32_t B = std::min<std::uint32_t>(B_max, (n - 1u) - j0);
        const void* norm_ptr = static_cast<const std::uint8_t*>(d_normed_) +
                               static_cast<std::size_t>(j0) * H * 2u;
        score_batch(norm_ptr, ids.data() + abs_pos + j0 + 1u, B);
      }

      const void* last_norm = static_cast<const std::uint8_t*>(d_normed_) +
                              static_cast<std::size_t>(n - 1u) * H * 2u;
      if (has_prev_norm != nullptr && prev_norm_bf16 != nullptr) {
        prev_norm_bf16->resize(H);
        cudaMemcpyAsync(prev_norm_bf16->data(), last_norm, static_cast<std::size_t>(H) * 2u,
                        cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        *has_prev_norm = true;
      }

      if (is_last_chunk && need_last_logits) {
        if (cfg_.lm_head_is_fp8) {
          launch_fp8_linear(last_norm, static_cast<const std::uint8_t*>(lm_head_w_),
                            lm_head_row_scales_, d_logits_, 1u, V, H, stream);
        } else {
          launch_bf16_linear(last_norm, lm_head_w_, d_logits_, 1u, V, H, stream);
        }
        hp->suppress_tok[0] = 0xFFFFFFFFu;
        cudaMemcpyAsync(d_suppress_tok_, &hp->suppress_tok[0], 4u, cudaMemcpyHostToDevice, s);
        launch_gpu_topk_multi_devsuppress(d_logits_, d_topk_scratch_, d_topk_out_, 1u, V, kTopKCap,
                                          d_suppress_tok_, stream);
        cudaMemcpyAsync(hp->topk, d_topk_out_, kTopKCap * sizeof(TopKEntry), cudaMemcpyDeviceToHost,
                        s);
        if (last_lse_out != nullptr) {
          launch_exact_logprobs_bf16(d_logits_, nullptr, d_logprob_rows_, 1u, V, stream);
          cudaMemcpyAsync(hp->lp_rows, d_logprob_rows_, sizeof(ExactLogprobRow),
                          cudaMemcpyDeviceToHost, s);
        }
        cudaStreamSynchronize(s);
        if (last_lse_out != nullptr) *last_lse_out = hp->lp_rows[0].lse;
      }
    } else if (is_last_chunk && need_last_logits) {
      const void* last_h = static_cast<const std::uint8_t*>(d_hidden_) +
                           static_cast<std::size_t>(n - 1u) * cfg_.hidden_size * 2u;
      launch_rms_norm_offset(last_h, final_norm_, d_normed_, 1u, cfg_.hidden_size,
                             cfg_.rms_norm_eps, stream);
      auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);
      if (last_lse_out != nullptr) {
        if (cfg_.lm_head_is_fp8) {
          launch_fp8_linear(d_normed_, static_cast<const std::uint8_t*>(lm_head_w_),
                            lm_head_row_scales_, d_logits_, 1u, cfg_.vocab_size, cfg_.hidden_size,
                            stream);
        } else {
          launch_bf16_linear(d_normed_, lm_head_w_, d_logits_, 1u, cfg_.vocab_size,
                             cfg_.hidden_size, stream);
        }
      } else {
        launch_lm_head_q2_exact(d_normed_, d_q2_codes_, d_q2_scales_, lm_head_w_,
                                lm_head_row_scales_, cfg_.lm_head_is_fp8, d_logits_, d_q2_row_max_,
                                d_q2_cand_count_, d_q2_cand_ids_, 1u, cfg_.vocab_size,
                                cfg_.hidden_size, cfg_.vocab_size, stream);
      }
      hp->suppress_tok[0] = 0xFFFFFFFFu;
      cudaMemcpyAsync(d_suppress_tok_, &hp->suppress_tok[0], 4u, cudaMemcpyHostToDevice, s);
      launch_gpu_topk_multi_devsuppress(d_logits_, d_topk_scratch_, d_topk_out_, 1u,
                                        cfg_.vocab_size, kTopKCap, d_suppress_tok_, stream);
      cudaMemcpyAsync(hp->topk, d_topk_out_, kTopKCap * sizeof(TopKEntry), cudaMemcpyDeviceToHost,
                      s);
      if (last_lse_out != nullptr) {
        launch_exact_logprobs_bf16(d_logits_, nullptr, d_logprob_rows_, 1u, cfg_.vocab_size,
                                   stream);
        cudaMemcpyAsync(hp->lp_rows, d_logprob_rows_, sizeof(ExactLogprobRow),
                        cudaMemcpyDeviceToHost, s);
      }
      cudaStreamSynchronize(s);
      if (last_lse_out != nullptr) *last_lse_out = hp->lp_rows[0].lse;
    }

    bk.seq_len += n;
    if (!use_bf16_attn_ && (pos0 + n > 64u)) {
      bk.fp8_valid_len = bk.seq_len;
      if (!use_splitk_tail) bk.quest_valid_len = bk.seq_len;
    }
    if (canvas_pos != nullptr && canvas_pos->pos_t.size() >= start_idx + done + n) {
      std::uint32_t mx = bk.rope_pos;
      for (std::uint32_t k = 0u; k < n; ++k) {
        const std::size_t idx = start_idx + done + k;
        mx = std::max({mx, canvas_pos->pos_t[idx], canvas_pos->pos_h[idx], canvas_pos->pos_w[idx]});
      }
      bk.rope_pos = mx + 1u;
    } else {
      bk.rope_pos += n;
    }
    bk.cached_tokens.insert(bk.cached_tokens.end(), ids.begin() + start_idx + done,
                            ids.begin() + start_idx + done + n);
    if (inline_ck != nullptr) {
      inline_ck->tokens.assign(ids.begin(), ids.begin() + inline_ckpt_abs);
      inline_ck->cache_salt = bk.cache_salt;
      inline_ck->rope_pos = inline_ckpt_abs;
      inline_ck->last_used = ++bk.ckpt_clock;
    } else if (inline_ckpt_at_end) {
      save_prefix_checkpoint(bank, stream);
    }
    done += n;

    if (yield_cb && done < count) {
      cudaStreamSynchronize(s);
      yield_cb();
    }
  }
  return true;
#endif
}

void MiniCpmoEngine::emit_decode_or_verify_step(int bank, std::uint32_t K, bool is_verify,
                                                void* stream, bool exact_full_logits) {
#if !GLITTER_HAS_CUDA
  (void)bank;
  (void)K;
  (void)is_verify;
  (void)stream;
  (void)exact_full_logits;
#else
  auto& bk = banks_[bank];
  launch_embed_gather(d_tok_ids_, embed_tokens_, d_hidden_, K, cfg_.hidden_size, cfg_.vocab_size,
                      stream);
  launch_rms_norm_offset(d_hidden_, layers_[0].input_norm, d_normed_, K, cfg_.hidden_size,
                         cfg_.rms_norm_eps, stream);

  const std::uint32_t qkvz_stride = cfg_.gdn_conv_dim() + cfg_.gdn_val_dim();
  static const bool prof = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_PROFILE");
    return (e && std::strcmp(e, "1") == 0);
  }();
  auto cu_s = static_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool do_prof =
      prof && (cudaStreamIsCapturing(cu_s, &cap_st) == cudaSuccess) &&
      (cap_st == cudaStreamCaptureStatusNone);
  double t_gdn_qkv = 0, t_gdn_op = 0, t_gdn_o = 0, t_attn_qkv = 0, t_attn_prep = 0,
         t_attn_op = 0, t_attn_o = 0, t_norm = 0, t_router = 0, t_moe = 0, t_lm = 0, t_topk = 0;
  cudaEvent_t pe0 = nullptr, pe1 = nullptr;
  if (do_prof) {
    cudaEventCreate(&pe0);
    cudaEventCreate(&pe1);
  }
  auto prof_mark = [&](double& acc, auto&& fn) {
    if (!do_prof) {
      fn();
      return;
    }
    cudaEventRecord(pe0, cu_s);
    fn();
    cudaEventRecord(pe1, cu_s);
    cudaEventSynchronize(pe1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, pe0, pe1);
    acc += ms;
  };

  static const bool allow_fuse_o_norm = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_FUSE_O_NORM");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  static const bool allow_decode_fp8_router = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_DECODE_FP8_ROUTER");
    return (e && std::strcmp(e, "1") == 0);
  }();

  for (std::uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
    const auto& lw = layers_[l];
    bool did_fused_o_norm = false;
    if (!lw.is_full) {
      prof_mark(t_gdn_qkv, [&]() {
        launch_dense_linear(d_normed_, nullptr, nullptr, 1.0f, lw.gdn_qkvz, d_proj_big_, K, nullptr,
                            nullptr, stream);
      });
      prof_mark(t_gdn_op, [&]() {
        if (!is_verify && K == 1u) {
          const void* z_ptr = static_cast<const std::uint8_t*>(d_proj_big_) +
                              static_cast<std::size_t>(cfg_.gdn_conv_dim()) * 2u;
          launch_gdn_decode_fused(bk.d_gdn_h[lw.gdn_idx], gdn_h_bf16_, bk.d_gdn_conv[lw.gdn_idx],
                                  d_proj_big_, lw.gdn_conv_w, d_normed_, lw.gdn_ba_w, lw.gdn_a_log,
                                  lw.gdn_dt_bias, d_gdn_gates_,
                                  d_gdn_gates_ + cfg_.linear_num_value_heads, z_ptr, lw.gdn_norm_w,
                                  d_attn_o_raw_, cfg_.linear_num_key_heads,
                                  cfg_.linear_num_value_heads, cfg_.hidden_size,
                                  cfg_.linear_head_dim, cfg_.rms_norm_eps, cfg_.rms_norm_eps,
                                  stream);
        } else {
          launch_gdn_verify_defer(bk.d_gdn_h[lw.gdn_idx], gdn_h_bf16_, bk.d_gdn_conv[lw.gdn_idx],
                                  bk.d_stage_qkv[lw.gdn_idx], bk.d_stage_gb[lw.gdn_idx],
                                  d_proj_big_, qkvz_stride, lw.gdn_conv_w, d_normed_, lw.gdn_ba_w,
                                  lw.gdn_a_log, lw.gdn_dt_bias, d_gdn_gates_, lw.gdn_norm_w,
                                  d_attn_o_raw_, K, cfg_.linear_num_key_heads,
                                  cfg_.linear_num_value_heads, cfg_.hidden_size,
                                  cfg_.linear_head_dim, cfg_.rms_norm_eps, cfg_.rms_norm_eps,
                                  stream, d_fuse_commit_dev_);
        }
      });
      prof_mark(t_gdn_o, [&]() {
        if (allow_fuse_o_norm && lw.gdn_out.q != nullptr && lw.gdn_out.N == 2048u &&
            lw.gdn_out.K == 4096u && K <= 16u) {
          launch_dense_o_resid_norm_decode(d_attn_o_raw_, lw.gdn_out, d_sub_out_, d_hidden_,
                                           lw.post_attn_norm, d_normed_, d_tc3_ws_ + 8190u, K,
                                           cfg_.rms_norm_eps, stream);
          did_fused_o_norm = true;
        } else {
          launch_dense_linear(d_attn_o_raw_, nullptr, nullptr, 1.0f, lw.gdn_out, d_sub_out_, K,
                              nullptr, nullptr, stream);
        }
      });
    } else {
      prof_mark(t_attn_qkv, [&]() {
        launch_dense_linear(d_normed_, nullptr, nullptr, 1.0f, lw.attn_qkv, d_proj_big_, K, nullptr,
                            nullptr, stream);
      });
      prof_mark(t_attn_prep, [&]() {
        const AttnFp8BankLayerView* fp8_opt =
            (!use_bf16_attn_ && bk.fp8_layers[lw.full_idx].k_fp8 != nullptr)
                ? &bk.fp8_layers[lw.full_idx]
                : nullptr;
        launch_attn_qkv_norm_mrope_cache(d_proj_big_, lw.attn_q_norm, lw.attn_k_norm, nullptr,
                                         nullptr, nullptr, 0u, d_step_pos_, d_z_or_q_,
                                         d_gdn_raw_or_gate_, bk.d_k_cache[lw.full_idx],
                                         bk.d_v_cache[lw.full_idx], K, cfg_.num_attention_heads,
                                         cfg_.num_key_value_heads, cfg_.attn_head_dim,
                                         cfg_.attn_rotary_dim, cfg_.rope_theta, cfg_.rms_norm_eps,
                                         stream, fp8_opt);
      });
      prof_mark(t_attn_op, [&]() {
        if (!use_bf16_attn_ && bk.fp8_layers[lw.full_idx].k_fp8 != nullptr) {
          launch_attn_decode_gqa8_fp8_splitk(
              d_z_or_q_, bk.fp8_layers[lw.full_idx], d_gdn_raw_or_gate_, d_attn_o_raw_, d_split_o_,
              d_split_ml_, d_decode_blk_scores_, d_decode_head_max_, d_attn_blk_lists_,
              d_attn_blk_counts_, d_attn_blk_mc_weight_, kMaxSparseSelBlks, K, d_step_pos_,
              cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.attn_head_dim,
              kMaxAttnSplits, force_dense_decode_, stream);
        } else {
          launch_attn_decode_gqa8_splitk(d_z_or_q_, bk.d_k_cache[lw.full_idx],
                                         bk.d_v_cache[lw.full_idx], d_gdn_raw_or_gate_,
                                         d_attn_o_raw_, d_split_o_, d_split_ml_, K, d_step_pos_,
                                         cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                         cfg_.attn_head_dim, kMaxAttnSplits, stream);
        }
      });
      prof_mark(t_attn_o, [&]() {
        if (allow_fuse_o_norm && lw.attn_o.q != nullptr && lw.attn_o.N == 2048u &&
            lw.attn_o.K == 4096u && K <= 16u) {
          launch_dense_o_resid_norm_decode(d_attn_o_raw_, lw.attn_o, d_sub_out_, d_hidden_,
                                           lw.post_attn_norm, d_normed_, d_tc3_ws_ + 8190u, K,
                                           cfg_.rms_norm_eps, stream);
          did_fused_o_norm = true;
        } else {
          launch_dense_linear(d_attn_o_raw_, nullptr, nullptr, 1.0f, lw.attn_o, d_sub_out_, K,
                              nullptr, nullptr, stream);
        }
      });
    }

    if (!did_fused_o_norm) {
      prof_mark(t_norm, [&]() {
        launch_residual_add_rms_norm_offset(d_hidden_, d_sub_out_, lw.post_attn_norm, d_normed_, K,
                                            cfg_.hidden_size, cfg_.rms_norm_eps, stream);
      });
    }

    bool router_built_tc3_plan = false;
    prof_mark(t_router, [&]() {
      if (allow_decode_fp8_router && lw.moe_router_fp8 != nullptr && lw.moe_router_sc != nullptr &&
          K <= 16u && cfg_.num_experts == 256u && cfg_.hidden_size == 2048u &&
          cfg_.num_experts_per_tok == 8u) {
        launch_moe_router_fp8_fused(d_normed_, lw.moe_router_fp8, lw.moe_router_sc,
                                    d_router_logits_, d_tc3_ws_ + 8191u, d_topk_ids_,
                                    d_topk_weights_, K, stream);
      } else if (K <= 16u && cfg_.num_experts == 256u && cfg_.hidden_size == 2048u &&
                 cfg_.num_experts_per_tok == 8u) {
        const bool fuse_plan = (K >= 2u && lw.moe_sh_gate.q != nullptr);
        launch_moe_router_bf16_fused(d_normed_, lw.moe_router, d_router_logits_,
                                     d_tc3_ws_ + 8191u, d_topk_ids_, d_topk_weights_, K, stream,
                                     fuse_plan ? d_tc3_ws_ : nullptr, fuse_plan);
        router_built_tc3_plan = fuse_plan;
      } else {
        launch_bf16_linear_f32(d_normed_, lw.moe_router, d_router_logits_, K, cfg_.num_experts,
                               cfg_.hidden_size, stream);
        launch_moe_router_softmax_topk(d_router_logits_, d_topk_ids_, d_topk_weights_, K,
                                       cfg_.num_experts, cfg_.num_experts_per_tok, stream);
      }
    });

    const int tap_slot = dspark_.loaded() ? MiniCpmoDsparkDrafter::tap_slot_for_layer(l) : -1;
    // Fuse final_norm_ right into layer 39's MoE blend+resid+norm epilogue (kills 1 launch!)
    const void* next_nw = (l + 1u < cfg_.num_hidden_layers) ? layers_[l + 1u].input_norm : final_norm_;

    prof_mark(t_moe, [&]() {
      // Write DSpark tap straight into its `[token, tap_slot, H]` slot inside the fused MoE epilogue
      // for ALL K >= 1 (kills 5 `dspark_tap_pack` launches + 5 global passes per verify step!)
      void* direct_tap = nullptr;
      std::uint32_t tap_stride = 0u;
      if (tap_slot >= 0) {
        direct_tap = static_cast<void*>(static_cast<std::uint8_t*>(d_dspark_taps_) +
                                        static_cast<std::size_t>(tap_slot) * cfg_.hidden_size * 2u);
        tap_stride = MiniCpmoDsparkDrafter::kNumTaps * cfg_.hidden_size;
      }
      launch_moe_decode_tc3_fused(
          d_normed_, d_topk_ids_, d_topk_weights_, lw.moe_routed, lw.moe_sh_gate, lw.moe_sh_up,
          lw.moe_sh_down, lw.moe_sh_gate_w, d_tc3_ws_, d_tc3_act_, d_moe_down_out_, d_sh_out_,
          d_hidden_, direct_tap, next_nw, d_normed_, K, cfg_.num_experts_per_tok, cfg_.hidden_size,
          cfg_.rms_norm_eps, stream, tap_stride, router_built_tc3_plan);
    });
  }

  prof_mark(t_lm, [&]() {
    if (exact_full_logits) {
      if (cfg_.lm_head_is_fp8) {
        launch_fp8_linear(d_normed_, static_cast<const std::uint8_t*>(lm_head_w_),
                          lm_head_row_scales_, d_logits_, K, cfg_.vocab_size, cfg_.hidden_size,
                          stream);
      } else {
        launch_bf16_linear(d_normed_, lm_head_w_, d_logits_, K, cfg_.vocab_size, cfg_.hidden_size,
                           stream);
      }
    } else {
      launch_lm_head_q2_exact(d_normed_, d_q2_codes_, d_q2_scales_, lm_head_w_, lm_head_row_scales_,
                              cfg_.lm_head_is_fp8, d_logits_, d_q2_row_max_, d_q2_cand_count_,
                              d_q2_cand_ids_, K, cfg_.vocab_size, cfg_.hidden_size, cfg_.vocab_size,
                              stream, is_verify ? d_suppress_tok_ : nullptr, false);
    }
  });
  prof_mark(t_topk, [&]() {
    if (is_verify && !exact_full_logits) {
      launch_lm_head_q2_cand_topk(d_logits_, d_q2_cand_count_, d_q2_cand_ids_, d_topk_out_, K,
                                  cfg_.vocab_size, kTopKCap, d_suppress_tok_, stream, false);
    } else {
      launch_gpu_topk_multi_devsuppress(d_logits_, d_topk_scratch_, d_topk_out_, K, cfg_.vocab_size,
                                        kTopKCap, d_suppress_tok_, stream);
    }
    if (exact_full_logits) {
      launch_exact_logprobs_bf16(d_logits_, nullptr, d_logprob_rows_, K, cfg_.vocab_size, stream);
    }
  });
  if (do_prof) {
    cudaEventDestroy(pe0);
    cudaEventDestroy(pe1);
    const double tot = t_gdn_qkv + t_gdn_op + t_gdn_o + t_attn_qkv + t_attn_prep + t_attn_op +
                       t_attn_o + t_norm + t_router + t_moe + t_lm + t_topk;
    static int pcnt = 0;
    if (++pcnt <= 3) {
      std::fprintf(stderr,
                   "[PROF K=%u %s] total=%.2f ms | gdn_qkv=%.2f gdn_op=%.2f gdn_o=%.2f | "
                   "attn_qkv=%.2f prep=%.2f attn=%.2f attn_o=%.2f | norm=%.2f router=%.2f "
                   "moe=%.2f | lm=%.2f topk=%.2f\n",
                   K, is_verify ? "VER" : "DEC", tot, t_gdn_qkv, t_gdn_op, t_gdn_o, t_attn_qkv,
                   t_attn_prep, t_attn_op, t_attn_o, t_norm, t_router, t_moe, t_lm, t_topk);
    }
  }
#endif
}

bool MiniCpmoEngine::run_decode_or_verify_step(int bank, const std::uint32_t* tokens,
                                               std::uint32_t K, bool is_verify,
                                               std::uint32_t suppress_tok, void* stream,
                                               std::string* err_out, bool exact_logprob,
                                               float* lse_out) {
#if !GLITTER_HAS_CUDA
  (void)bank;
  (void)tokens;
  (void)K;
  (void)is_verify;
  (void)suppress_tok;
  (void)stream;
  (void)exact_logprob;
  (void)lse_out;
  if (err_out) *err_out = "CUDA disabled";
  return false;
#else
  auto& bk = banks_[bank];
  if (K == 0u || K > kMaxVerifyK) {
    if (err_out) *err_out = "Invalid decode/verify K";
    return false;
  }
  if (!is_verify) flush_pending_gdn_commit(bank, stream);
  if (!use_bf16_attn_ && bk.fp8_valid_len < bk.seq_len) {
    for (std::uint32_t fi = 0u; fi < kNumFullLayers; ++fi) {
      launch_attn_sync_fp8_kv(bk.d_k_cache[fi], bk.d_v_cache[fi], bk.fp8_layers[fi],
                              bk.fp8_valid_len, bk.seq_len, cfg_.num_key_value_heads, stream);
    }
    bk.fp8_valid_len = bk.seq_len;
  }

  auto s = static_cast<cudaStream_t>(stream);
  auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);
  std::memcpy(hp->tok_ids, tokens, K * sizeof(std::uint32_t));
  hp->step_pos[0] = bk.seq_len;
  hp->step_pos[1] = bk.rope_pos;
  hp->fuse_commit = is_verify ? bk.pending_gdn_commit : 0u;
  hp->suppress_tok[0] = suppress_tok;

  cudaMemcpyAsync(d_tok_ids_, hp->tok_ids, K * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_step_pos_, hp->step_pos, 2u * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_fuse_commit_dev_, &hp->fuse_commit, sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_suppress_tok_, &hp->suppress_tok[0], sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, s);

  // Graph slot: slot 1 = serial K=1 decode; slots 2..16 = verify K=2..16
  const std::uint32_t gslot = is_verify ? K : 1u;
  if (!exact_logprob && allow_cuda_graphs_ && !bk.decode_graph_failed[gslot]) {
    if (bk.decode_graphs[gslot]) {
      if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(bk.decode_graphs[gslot]), s) !=
          cudaSuccess) {
        (void)cudaGetLastError();
        bk.decode_graph_failed[gslot] = true;
        emit_decode_or_verify_step(bank, K, is_verify, stream, false);
      }
    } else if (bk.decode_warmup[gslot] < 1u) {
      ++bk.decode_warmup[gslot];
      emit_decode_or_verify_step(bank, K, is_verify, stream, false);
    } else {
      cudaGraph_t graph = nullptr;
      if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_decode_or_verify_step(bank, K, is_verify, stream, false);
        if (cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr) {
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
            bk.decode_graphs[gslot] = exec;
            cudaGraphDestroy(graph);
            cudaGraphLaunch(exec, s);
          } else {
            cudaGraphDestroy(graph);
            bk.decode_graph_failed[gslot] = true;
            emit_decode_or_verify_step(bank, K, is_verify, stream, false);
          }
        } else {
          (void)cudaGetLastError();
          bk.decode_graph_failed[gslot] = true;
          emit_decode_or_verify_step(bank, K, is_verify, stream, false);
        }
      } else {
        (void)cudaGetLastError();
        bk.decode_graph_failed[gslot] = true;
        emit_decode_or_verify_step(bank, K, is_verify, stream, false);
      }
    }
  } else {
    emit_decode_or_verify_step(bank, K, is_verify, stream, exact_logprob);
  }

  cudaMemcpyAsync(hp->topk, d_topk_out_, K * kTopKCap * sizeof(TopKEntry), cudaMemcpyDeviceToHost,
                  s);
  if (exact_logprob) {
    cudaMemcpyAsync(hp->lp_rows, d_logprob_rows_, K * sizeof(ExactLogprobRow),
                    cudaMemcpyDeviceToHost, s);
  }
  cudaStreamSynchronize(s);
  if (exact_logprob && lse_out != nullptr) *lse_out = hp->lp_rows[0].lse;
  if (is_verify) bk.pending_gdn_commit = 0u;
  return true;
#endif
}

bool MiniCpmoEngine::run_batched_decode_step(const int* banks, const std::uint32_t* tokens,
                                             const std::uint32_t* suppress_toks, std::uint32_t B,
                                             void* stream, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)banks;
  (void)tokens;
  (void)suppress_toks;
  (void)B;
  (void)stream;
  if (err_out) *err_out = "CUDA disabled";
  return false;
#else
  if (B == 0u || B > kMaxVerifyK) {
    if (err_out) *err_out = "Invalid batched decode size";
    return false;
  }
  auto s = static_cast<cudaStream_t>(stream);
  auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);

  for (std::uint32_t r = 0u; r < B; ++r) {
    const int b = banks[r];
    if (b < 0 || b >= num_banks_) {
      if (err_out) *err_out = "Invalid bank index in batched decode";
      return false;
    }
    auto& bk = banks_[b];
    flush_pending_gdn_commit(b, stream);
    if (!use_bf16_attn_ && bk.fp8_valid_len < bk.seq_len) {
      for (std::uint32_t fi = 0u; fi < kNumFullLayers; ++fi) {
        launch_attn_sync_fp8_kv(bk.d_k_cache[fi], bk.d_v_cache[fi], bk.fp8_layers[fi],
                                bk.fp8_valid_len, bk.seq_len, cfg_.num_key_value_heads, stream);
      }
      bk.fp8_valid_len = bk.seq_len;
    }
    hp->tok_ids[r] = tokens[r];
    hp->step_pos[2u * r + 0u] = bk.seq_len;
    hp->step_pos[2u * r + 1u] = bk.rope_pos;
    hp->suppress_tok[r] = suppress_toks ? suppress_toks[r] : 0xFFFFFFFFu;
  }

  cudaMemcpyAsync(d_tok_ids_, hp->tok_ids, B * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_step_pos_, hp->step_pos, 2u * B * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                  s);
  cudaMemcpyAsync(d_suppress_tok_, hp->suppress_tok, B * sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, s);

  // Full 40-layer coalesced M=B forward pass: ONE NVFP4 weight read across all B concurrent users!
  launch_embed_gather(d_tok_ids_, embed_tokens_, d_hidden_, B, cfg_.hidden_size, cfg_.vocab_size,
                      stream);
  launch_rms_norm_offset(d_hidden_, layers_[0].input_norm, d_normed_, B, cfg_.hidden_size,
                         cfg_.rms_norm_eps, stream);

  const std::uint32_t qkvz_stride = cfg_.gdn_conv_dim() + cfg_.gdn_val_dim();
  const std::size_t qkv_row_bytes =
      static_cast<std::size_t>(cfg_.attn_q_dim() * 2u + cfg_.attn_kv_dim() * 2u) * 2u;
  const std::size_t q_row_bytes = static_cast<std::size_t>(cfg_.attn_q_dim()) * 2u;

  void* h_ptrs[kMaxBanks]{};
  float* conv_ptrs[kMaxBanks]{};

  for (std::uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
    const auto& lw = layers_[l];
    if (!lw.is_full) {
      launch_dense_linear(d_normed_, nullptr, nullptr, 1.0f, lw.gdn_qkvz, d_proj_big_, B, nullptr,
                          nullptr, stream);
      for (std::uint32_t r = 0u; r < B; ++r) {
        const auto& bk = banks_[banks[r]];
        h_ptrs[r] = bk.d_gdn_h[lw.gdn_idx];
        conv_ptrs[r] = bk.d_gdn_conv[lw.gdn_idx];
      }
      launch_gdn_decode_batched(h_ptrs, gdn_h_bf16_, conv_ptrs, B, d_proj_big_, qkvz_stride,
                                lw.gdn_conv_w, d_normed_, lw.gdn_ba_w, lw.gdn_a_log, lw.gdn_dt_bias,
                                d_gdn_gates_, lw.gdn_norm_w, d_attn_o_raw_,
                                cfg_.linear_num_key_heads, cfg_.linear_num_value_heads,
                                cfg_.hidden_size, cfg_.linear_head_dim, cfg_.rms_norm_eps,
                                cfg_.rms_norm_eps, stream);
      launch_dense_linear(d_attn_o_raw_, nullptr, nullptr, 1.0f, lw.gdn_out, d_sub_out_, B, nullptr,
                          nullptr, stream);
    } else {
      launch_dense_linear(d_normed_, nullptr, nullptr, 1.0f, lw.attn_qkv, d_proj_big_, B, nullptr,
                          nullptr, stream);
      for (std::uint32_t r = 0u; r < B; ++r) {
        auto& bk = banks_[banks[r]];
        const void* qkv_r =
            static_cast<const std::uint8_t*>(d_proj_big_) + static_cast<std::size_t>(r) * qkv_row_bytes;
        void* q_r = static_cast<std::uint8_t*>(d_z_or_q_) + static_cast<std::size_t>(r) * q_row_bytes;
        void* gate_r = static_cast<std::uint8_t*>(d_gdn_raw_or_gate_) +
                       static_cast<std::size_t>(r) * q_row_bytes;
        void* o_r =
            static_cast<std::uint8_t*>(d_attn_o_raw_) + static_cast<std::size_t>(r) * q_row_bytes;
        const std::uint32_t* pos_r = d_step_pos_ + 2u * r;
        const AttnFp8BankLayerView* fp8_opt =
            (!use_bf16_attn_ && bk.fp8_layers[lw.full_idx].k_fp8 != nullptr)
                ? &bk.fp8_layers[lw.full_idx]
                : nullptr;
        launch_attn_qkv_norm_mrope_cache(qkv_r, lw.attn_q_norm, lw.attn_k_norm, nullptr, nullptr,
                                         nullptr, 0u, pos_r, q_r, gate_r, bk.d_k_cache[lw.full_idx],
                                         bk.d_v_cache[lw.full_idx], 1u, cfg_.num_attention_heads,
                                         cfg_.num_key_value_heads, cfg_.attn_head_dim,
                                         cfg_.attn_rotary_dim, cfg_.rope_theta, cfg_.rms_norm_eps,
                                         stream, fp8_opt);
        if (fp8_opt != nullptr) {
          launch_attn_decode_gqa8_fp8_splitk(
              q_r, *fp8_opt, gate_r, o_r, d_split_o_, d_split_ml_, d_decode_blk_scores_,
              d_decode_head_max_, d_attn_blk_lists_, d_attn_blk_counts_, d_attn_blk_mc_weight_,
              kMaxSparseSelBlks, 1u, pos_r, cfg_.num_attention_heads, cfg_.num_key_value_heads,
              cfg_.attn_head_dim, kMaxAttnSplits, force_dense_decode_, stream);
        } else {
          launch_attn_decode_gqa8_splitk(q_r, bk.d_k_cache[lw.full_idx], bk.d_v_cache[lw.full_idx],
                                         gate_r, o_r, d_split_o_, d_split_ml_, 1u, pos_r,
                                         cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                         cfg_.attn_head_dim, kMaxAttnSplits, stream);
        }
      }
      launch_dense_linear(d_attn_o_raw_, nullptr, nullptr, 1.0f, lw.attn_o, d_sub_out_, B, nullptr,
                          nullptr, stream);
    }

    launch_residual_add_rms_norm_offset(d_hidden_, d_sub_out_, lw.post_attn_norm, d_normed_, B,
                                        cfg_.hidden_size, cfg_.rms_norm_eps, stream);
    launch_bf16_linear_f32(d_normed_, lw.moe_router, d_router_logits_, B, cfg_.num_experts,
                           cfg_.hidden_size, stream);
    launch_moe_router_softmax_topk(d_router_logits_, d_topk_ids_, d_topk_weights_, B,
                                   cfg_.num_experts, cfg_.num_experts_per_tok, stream);

    const int tap_slot = dspark_.loaded() ? MiniCpmoDsparkDrafter::tap_slot_for_layer(l) : -1;
    const void* next_nw = (l + 1u < cfg_.num_hidden_layers) ? layers_[l + 1u].input_norm : nullptr;
    void* direct_tap = (tap_slot >= 0) ? d_sub_out_ : nullptr;
    launch_moe_decode_tc3_fused(d_normed_, d_topk_ids_, d_topk_weights_, lw.moe_routed,
                                lw.moe_sh_gate, lw.moe_sh_up, lw.moe_sh_down, lw.moe_sh_gate_w,
                                d_tc3_ws_, d_tc3_act_, d_moe_down_out_, d_sh_out_, d_hidden_,
                                direct_tap, next_nw, d_normed_, B, cfg_.num_experts_per_tok,
                                cfg_.hidden_size, cfg_.rms_norm_eps, stream);
    if (tap_slot >= 0) {
      launch_dspark_tap_pack(d_sub_out_, d_dspark_taps_, B, cfg_.hidden_size,
                             static_cast<std::uint32_t>(tap_slot), MiniCpmoDsparkDrafter::kNumTaps,
                             stream);
    }
  }

  launch_rms_norm_offset(d_hidden_, final_norm_, d_normed_, B, cfg_.hidden_size, cfg_.rms_norm_eps,
                         stream);
  launch_lm_head_q2_exact(d_normed_, d_q2_codes_, d_q2_scales_, lm_head_w_, lm_head_row_scales_,
                          cfg_.lm_head_is_fp8, d_logits_, d_q2_row_max_, d_q2_cand_count_,
                          d_q2_cand_ids_, B, cfg_.vocab_size, cfg_.hidden_size, cfg_.vocab_size,
                          stream);
  launch_gpu_topk_multi_devsuppress(d_logits_, d_topk_scratch_, d_topk_out_, B, cfg_.vocab_size,
                                    kTopKCap, d_suppress_tok_, stream, /*per_row_suppress=*/true);

  if (dspark_.loaded()) {
    const std::size_t row_taps_bytes =
        static_cast<std::size_t>(MiniCpmoDsparkDrafter::kNumTaps) * cfg_.hidden_size * 2u;
    for (std::uint32_t r = 0u; r < B; ++r) {
      const int b = banks[r];
      const void* tap_r = static_cast<const std::uint8_t*>(d_dspark_taps_) + r * row_taps_bytes;
      if (!dspark_.append_context(b, tap_r, 1u, banks_[b].seq_len, stream, err_out)) return false;
    }
  }

  cudaMemcpyAsync(hp->topk, d_topk_out_, B * kTopKCap * sizeof(TopKEntry), cudaMemcpyDeviceToHost,
                  s);
  cudaStreamSynchronize(s);
  return true;
#endif
}

TokenLogprob MiniCpmoEngine::build_token_logprob(std::uint32_t tok_id, float lse,
                                                 const TopKEntry* row_topk,
                                                 std::uint32_t top_k_count, void* stream) const {
  TokenLogprob lp;
  lp.token_id = tok_id;
  lp.has_logprob = true;
  lp.rank = 1u;
  bool found = false;
  for (std::uint32_t i = 0u; i < kTopKCap; ++i) {
    if (row_topk[i].idx >= cfg_.vocab_size) continue;
    if (row_topk[i].idx == tok_id) {
      lp.logprob = std::min(0.0f, row_topk[i].val - lse);
      lp.rank = i + 1u;
      found = true;
      break;
    }
  }
  if (!found) {
#if GLITTER_HAS_CUDA
    if (d_logits_ != nullptr && tok_id < cfg_.vocab_size) {
      std::uint16_t raw_bf16 = 0u;
      auto s = static_cast<cudaStream_t>(stream);
      cudaMemcpyAsync(&raw_bf16,
                      static_cast<const std::uint8_t*>(d_logits_) +
                          static_cast<std::size_t>(tok_id) * 2u,
                      2u, cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
      float val = 0.0f;
      const std::uint32_t u = static_cast<std::uint32_t>(raw_bf16) << 16;
      std::memcpy(&val, &u, 4);
      lp.logprob = std::min(0.0f, val - lse);
    }
#else
    (void)stream;
#endif
  }
  const std::uint32_t lim = std::min<std::uint32_t>(top_k_count, kTopKCap);
  lp.top_logprobs.reserve(lim);
  for (std::uint32_t i = 0u; i < lim; ++i) {
    if (row_topk[i].idx < cfg_.vocab_size) {
      lp.top_logprobs.emplace_back(row_topk[i].idx, std::min(0.0f, row_topk[i].val - lse));
    }
  }
  return lp;
}

std::uint32_t MiniCpmoEngine::sample_from_topk(const TopKEntry* row_topk,
                                               const GenerateParams& params,
                                               const std::vector<std::uint32_t>& gen_history,
                                               const MiniCpmoToolChoiceState* tc_state,
                                               bool in_thinking,
                                               std::uint64_t& rng_state,
                                               bool suppress_stop) const {
  std::vector<std::pair<float, std::uint32_t>> cands;
  cands.reserve(kTopKCap);
  const bool suppress_stop_for_min =
      suppress_stop ||
      (!params.ignore_eos && params.min_tokens > 0u && gen_history.size() < params.min_tokens);
  for (std::uint32_t i = 0u; i < kTopKCap; ++i) {
    float v = row_topk[i].val;
    const std::uint32_t id = row_topk[i].idx;
    if (id >= cfg_.vocab_size) continue;
    if (suppress_stop_for_min && tok_.is_stop_id(id)) continue;
    auto lb = params.logit_bias.find(id);
    if (lb != params.logit_bias.end()) v += lb->second;
    if (params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f ||
        params.frequency_penalty != 0.0f) {
      std::uint32_t cnt = 0u;
      const std::size_t win = std::min<std::size_t>(gen_history.size(), 512u);
      for (std::size_t j = gen_history.size() - win; j < gen_history.size(); ++j) {
        if (gen_history[j] == id) ++cnt;
      }
      if (cnt > 0u) {
        if (params.repetition_penalty != 1.0f) {
          v = (v > 0.0f) ? (v / params.repetition_penalty) : (v * params.repetition_penalty);
        }
        v -= params.presence_penalty + params.frequency_penalty * static_cast<float>(cnt);
      }
    }
    cands.emplace_back(v, id);
  }
  if (tc_state) tc_state->filter_candidates(cands, in_thinking);
  if (cands.empty()) return row_topk[0].idx;

  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  });

  if (params.temperature <= 0.01f) return cands[0].second;

  const std::size_t lim =
      (params.top_k > 0u) ? std::min<std::size_t>(cands.size(), params.top_k) : cands.size();
  const float inv_t = 1.0f / params.temperature;
  const float max_l = cands[0].first;
  std::vector<float> probs(lim);
  float sum = 0.0f;
  for (std::size_t i = 0; i < lim; ++i) {
    probs[i] = std::exp((cands[i].first - max_l) * inv_t);
    sum += probs[i];
  }
  const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
  for (float& p : probs) p *= inv_sum;

  // Top-p truncation
  std::size_t keep = lim;
  if (params.top_p > 0.0f && params.top_p < 1.0f) {
    float cum = 0.0f;
    for (std::size_t i = 0; i < lim; ++i) {
      cum += probs[i];
      if (cum >= params.top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  float keep_sum = 0.0f;
  for (std::size_t i = 0; i < keep; ++i) keep_sum += probs[i];

  // xorshift64*
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  const double u =
      static_cast<double>((rng_state * 0x2545F4914F6CDD1Dull) >> 11) * (1.0 / 9007199254740992.0);
  double r = u * keep_sum;
  for (std::size_t i = 0; i < keep; ++i) {
    r -= probs[i];
    if (r <= 0.0) return cands[i].second;
  }
  return cands[0].second;
}

bool MiniCpmoEngine::chat(const std::vector<ChatMessage>& messages, const GenerateParams& params,
                          GenerateResult& out, void* stream, std::string* err_out) {
  std::vector<std::size_t> ckpt_segs;
  const bool enable_th = params.enable_thinking && !params.skip_thinking;
  auto segs = build_minicpmo_chat_segments(messages, params.tool_schema_jsons, enable_th, true,
                                           params.use_tts_template, &ckpt_segs);

  // Collect multimodal payloads (prefer direct params.images/audios, else decode ContentPart URLs)
  struct OwnedImg {
    std::vector<std::uint8_t> rgb;
    std::uint32_t w{0};
    std::uint32_t h{0};
  };
  struct ImgRef {
    const std::uint8_t* rgb{nullptr};
    std::uint32_t w{0};
    std::uint32_t h{0};
  };
  struct AudRef {
    const float* pcm{nullptr};
    std::size_t len{0};
  };
  std::vector<OwnedImg> decoded_imgs;
  std::vector<std::vector<float>> decoded_auds;
  std::vector<ImgRef> img_refs;
  std::vector<AudRef> aud_refs;

  if (!params.images.empty()) {
    for (const auto& img : params.images) img_refs.push_back({img.rgb, img.width, img.height});
  } else {
    for (const auto& m : messages) {
      for (const auto& p : m.parts) {
        if (p.kind == ContentPart::Kind::Image && !p.media_url.empty()) {
          OwnedImg oi;
          if (!decode_image_uri_or_path(p.media_url, oi.w, oi.h, oi.rgb, err_out)) return false;
          decoded_imgs.push_back(std::move(oi));
        }
      }
    }
    for (const auto& oi : decoded_imgs) img_refs.push_back({oi.rgb.data(), oi.w, oi.h});
  }
  if (!params.audios.empty()) {
    for (const auto& a : params.audios) aud_refs.push_back({a.pcm_16k, a.num_samples});
  } else {
    for (const auto& m : messages) {
      for (const auto& p : m.parts) {
        if (p.kind == ContentPart::Kind::Audio && !p.media_url.empty()) {
          std::vector<float> pcm;
          if (!decode_audio_uri_or_path(p.media_url, pcm, err_out)) return false;
          decoded_auds.push_back(std::move(pcm));
        }
      }
    }
    for (const auto& a : decoded_auds) aud_refs.push_back({a.data(), a.size()});
  }

  // Fast text-only path (zero multimodal overhead)
  if (img_refs.empty() && aud_refs.empty()) {
    std::vector<std::uint32_t> ckpt_lens;
    auto prompt_ids = tokenize_minicpmo_segments(tok_, segs, &ckpt_segs, &ckpt_lens);
    if (prompt_ids.empty()) {
      if (err_out) *err_out = "MiniCPM-o chat produced empty token sequence";
      return false;
    }
    return generate_ids(prompt_ids, params, out, stream, err_out, &ckpt_lens, enable_th);
  }

#if !GLITTER_HAS_CUDA
  if (err_out) *err_out = "Multimodal MiniCPM-o chat requires CUDA";
  return false;
#else
  auto s = static_cast<cudaStream_t>(stream);
  struct EncImg {
    CanvasImageSpec spec;
    std::uint32_t feat_off{0};
    std::uint32_t total_toks{0};
  };
  struct EncAud {
    std::uint32_t feat_off{0};
    std::uint32_t total_toks{0};
  };
  struct RawBlock {
    std::vector<std::uint16_t> host_copy;  // Staging when multiple blocks exist
    const void* dev_ptr{nullptr};
    std::uint32_t n_tok{0};
  };

  std::vector<EncImg> enc_imgs;
  std::vector<EncAud> enc_auds;
  void* d_mm_concat = nullptr;
  struct MmGuard {
    void*& ptr;
    ~MmGuard() {
      if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
      }
    }
  } mm_guard{d_mm_concat};

  std::vector<std::vector<std::uint8_t>> staged_gpu_blocks;
  std::uint32_t total_mm_toks = 0u;
  double vis_ms = 0.0, aud_ms = 0.0;

  if (!img_refs.empty()) {
    if (!vision_.loaded()) {
      if (err_out) *err_out = "MiniCPM-o vision encoder not loaded";
      return false;
    }
    const auto tv0 = std::chrono::steady_clock::now();
    for (const auto& ir : img_refs) {
      const void* d_vis = nullptr;
      std::uint32_t n_tok = 0u;
      CanvasImageSpec spec;
      if (!vision_.encode_rgb_hd(ir.rgb, ir.w, ir.h, params.vision_max_slice_nums, d_vis, n_tok,
                                 spec, stream, err_out))
        return false;
      std::vector<std::uint8_t> blk(static_cast<std::size_t>(n_tok) * cfg_.hidden_size * 2u);
      cudaMemcpyAsync(blk.data(), d_vis, blk.size(), cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
      enc_imgs.push_back(EncImg{spec, total_mm_toks, n_tok});
      total_mm_toks += n_tok;
      staged_gpu_blocks.push_back(std::move(blk));
    }
    vis_ms = elapsed_ms(tv0);
  }
  if (!aud_refs.empty()) {
    if (!audio_.loaded()) {
      if (err_out) *err_out = "MiniCPM-o audio encoder not loaded";
      return false;
    }
    const auto ta0 = std::chrono::steady_clock::now();
    for (const auto& ar : aud_refs) {
      const void* d_aud = nullptr;
      std::uint32_t n_tok = 0u;
      if (!audio_.encode_pcm_16k(ar.pcm, ar.len, false, d_aud, n_tok, stream, err_out))
        return false;
      if (n_tok > 0u) {
        std::vector<std::uint8_t> blk(static_cast<std::size_t>(n_tok) * cfg_.hidden_size * 2u);
        cudaMemcpyAsync(blk.data(), d_aud, blk.size(), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        enc_auds.push_back(EncAud{total_mm_toks, n_tok});
        total_mm_toks += n_tok;
        staged_gpu_blocks.push_back(std::move(blk));
      } else {
        enc_auds.push_back(EncAud{total_mm_toks, 0u});
      }
    }
    aud_ms = elapsed_ms(ta0);
  }

  if (total_mm_toks > 0u) {
    const std::size_t tot_bytes = static_cast<std::size_t>(total_mm_toks) * cfg_.hidden_size * 2u;
    if (cudaMalloc(&d_mm_concat, tot_bytes) != cudaSuccess) {
      if (err_out) *err_out = "MiniCPM-o cudaMalloc multimodal concat buffer failed";
      return false;
    }
    std::size_t dst_off = 0u;
    for (const auto& blk : staged_gpu_blocks) {
      cudaMemcpyAsync(static_cast<std::uint8_t*>(d_mm_concat) + dst_off, blk.data(), blk.size(),
                      cudaMemcpyHostToDevice, s);
      dst_off += blk.size();
    }
  }

  // Expand `(<image>./</image>)` and `<audio>./</audio>` placeholders into exact token spans,
  // `mm_map`, and 3D Canvas M-RoPE coordinates!
  std::vector<std::uint32_t> prompt_ids;
  std::vector<std::int32_t> mm_map;
  std::vector<std::uint32_t> ckpt_lens;
  CanvasStreamPositions canvas;
  CanvasPos3D canvas_pos;
  std::size_t img_cursor = 0u, aud_cursor = 0u;

  auto push_text_str = [&](std::string_view sv, bool allow_sp) {
    if (sv.empty()) return;
    const auto toks = tok_.encode(sv, allow_sp);
    prompt_ids.insert(prompt_ids.end(), toks.begin(), toks.end());
    mm_map.insert(mm_map.end(), toks.size(), -1);
    canvas.emit_text(static_cast<std::uint32_t>(toks.size()), canvas_pos);
  };
  auto push_single = [&](std::uint32_t id, std::int32_t mm_idx) {
    prompt_ids.push_back(id);
    mm_map.push_back(mm_idx);
  };

  constexpr std::string_view kImgPh = "(<image>./</image>)";
  constexpr std::string_view kAudPh = "<audio>./</audio>";

  for (std::size_t si = 0; si < segs.size(); ++si) {
    for (std::size_t ci : ckpt_segs) {
      if (ci == si) ckpt_lens.push_back(static_cast<std::uint32_t>(prompt_ids.size()));
    }
    const auto& seg = segs[si];
    if (seg.allow_special) {
      push_text_str(seg.text, true);
      continue;
    }
    std::string_view sv = seg.text;
    std::size_t pos = 0u;
    while (pos < sv.size()) {
      const auto p_img = sv.find(kImgPh, pos);
      const auto p_aud = sv.find(kAudPh, pos);
      const auto p_next = std::min(p_img, p_aud);
      if (p_next == std::string_view::npos) {
        push_text_str(sv.substr(pos), false);
        break;
      }
      if (p_next > pos) push_text_str(sv.substr(pos, p_next - pos), false);
      if (p_next == p_img) {
        if (img_cursor < enc_imgs.size()) {
          const auto& ei = enc_imgs[img_cursor++];
          push_text_str("(", false);
          canvas.emit_image(ei.spec, canvas_pos);
          std::uint32_t f_idx = ei.feat_off;
          if (tok_.image_start_id() != 0xFFFFFFFFu) push_single(tok_.image_start_id(), -1);
          for (std::uint32_t k = 0u; k < ei.spec.thumb_tokens; ++k)
            push_single(tok_.unk_id(), static_cast<std::int32_t>(f_idx++));
          if (tok_.image_end_id() != 0xFFFFFFFFu) push_single(tok_.image_end_id(), -1);
          if (ei.spec.num_slices() > 0u) {
            for (std::uint32_t gr = 0u; gr < ei.spec.rows; ++gr) {
              for (std::uint32_t gc = 0u; gc < ei.spec.cols; ++gc) {
                if (tok_.slice_start_id() != 0xFFFFFFFFu) push_single(tok_.slice_start_id(), -1);
                for (std::uint32_t k = 0u; k < ei.spec.slice_tokens; ++k)
                  push_single(tok_.unk_id(), static_cast<std::int32_t>(f_idx++));
                if (tok_.slice_end_id() != 0xFFFFFFFFu) push_single(tok_.slice_end_id(), -1);
              }
              if (gr + 1u < ei.spec.rows) push_single(tok_.newline_id(), -1);
            }
          }
          push_text_str(")", false);
        } else {
          push_text_str(kImgPh, false);
        }
        pos = p_next + kImgPh.size();
      } else {
        if (aud_cursor < enc_auds.size()) {
          const auto& ea = enc_auds[aud_cursor++];
          const std::uint32_t a_tok = (tok_.audio_placeholder_id() != 0xFFFFFFFFu)
                                          ? tok_.audio_placeholder_id()
                                          : tok_.unk_id();
          for (std::uint32_t k = 0u; k < ea.total_toks; ++k) {
            push_single(a_tok, static_cast<std::int32_t>(ea.feat_off + k));
          }
          canvas.emit_text(ea.total_toks, canvas_pos);
        } else {
          push_text_str(kAudPh, false);
        }
        pos = p_next + kAudPh.size();
      }
    }
  }
  for (std::size_t ci : ckpt_segs) {
    if (ci == segs.size()) ckpt_lens.push_back(static_cast<std::uint32_t>(prompt_ids.size()));
  }

  if (prompt_ids.empty()) {
    if (err_out) *err_out = "MiniCPM-o multimodal chat produced empty token sequence";
    return false;
  }

  const bool ok =
      generate_ids(prompt_ids, params, out, stream, err_out, &ckpt_lens, enable_th,
                   !enc_imgs.empty() ? &canvas_pos : nullptr, d_mm_concat,
                   mm_map.empty() ? nullptr : &mm_map);
  out.vision_ms = vis_ms;
  out.audio_ms = aud_ms;
  return ok;
#endif
}

bool MiniCpmoEngine::generate_prompt(std::string_view prompt, const GenerateParams& params,
                                     GenerateResult& out, void* stream, std::string* err_out) {
  auto prompt_ids = tok_.encode(prompt, true);
  if (prompt_ids.empty()) {
    if (err_out) *err_out = "MiniCPM-o generate_prompt produced empty tokens";
    return false;
  }
  return generate_ids(prompt_ids, params, out, stream, err_out, nullptr, false);
}

bool MiniCpmoEngine::generate_ids(const std::vector<std::uint32_t>& prompt_ids,
                                  const GenerateParams& params, GenerateResult& out, void* stream,
                                  std::string* err_out,
                                  const std::vector<std::uint32_t>* ckpt_lens,
                                  bool start_in_thinking, const CanvasPos3D* canvas_pos,
                                  const void* mm_feats_bf16,
                                  const std::vector<std::int32_t>* mm_map) {
  if (!loaded_) {
    if (err_out) *err_out = "MiniCpmoEngine not loaded";
    return false;
  }
  const int bank = std::clamp(params.kv_bank, 0, num_banks_ - 1);
  out = GenerateResult{};
  out.kv_bank = bank;
  out.prompt_tokens = static_cast<std::uint32_t>(prompt_ids.size());

#if !GLITTER_HAS_CUDA
  (void)stream;
  (void)ckpt_lens;
  (void)start_in_thinking;
  (void)canvas_pos;
  (void)mm_feats_bf16;
  (void)mm_map;
  if (err_out) *err_out = "MiniCpmoEngine requires CUDA backend";
  return false;
#else
  auto& bk = banks_[bank];
  const auto t_prefill0 = std::chrono::steady_clock::now();

  try_restore_best_prefix(bank, prompt_ids, params.cache_salt, params.return_prompt_logprobs,
                          stream);
  out.cached_tokens = bk.seq_len;

  const std::uint32_t chunk_sz =
      (params.prefill_chunk_override > 0u) ? params.prefill_chunk_override : cfg_.prefill_chunk;

  std::uint32_t cur = bk.seq_len;
  const std::uint32_t total = static_cast<std::uint32_t>(prompt_ids.size());
  const bool want_dspark_ctx = dspark_.loaded() && !params.disable_dspark &&
                               !params.return_logprobs && params.max_tokens > 1u;
  const bool use_inline_ne =
      allow_inline_near_end() && gdn_h_bf16_ && (canvas_pos == nullptr) &&
      (bk.rope_pos == bk.seq_len);
  const auto eff_ckpts =
      augment_prefix_checkpoints(ckpt_lens, total, params.return_prompt_logprobs, use_inline_ne);

  bool has_prev_norm = false;
  std::vector<std::uint16_t> prev_norm_bf16;
  float last_lse = 0.0f;
  if (params.return_prompt_logprobs) out.prompt_logprobs.reserve(total);

  for (std::uint32_t cl : eff_ckpts) {
    if (cl > cur && cl < total) {
      if (!prefill_range(bank, prompt_ids, cur, cl - cur, chunk_sz, false, want_dspark_ctx,
                         canvas_pos, mm_feats_bf16, mm_map, stream, params.on_quantum_yield,
                         params.should_cancel, err_out, false,
                         params.return_prompt_logprobs ? &out.prompt_logprobs : nullptr,
                         params.prompt_top_logprobs, &has_prev_norm, &prev_norm_bf16, nullptr))
        return false;
      if (params.should_cancel && params.should_cancel()) {
        out.finish_reason = "interrupted";
        return true;
      }
      save_prefix_checkpoint(bank, stream);
      cur = cl;
    }
  }
  if (cur < total) {
    if (!prefill_range(bank, prompt_ids, cur, total - cur, chunk_sz, params.max_tokens > 0u,
                       want_dspark_ctx, canvas_pos, mm_feats_bf16, mm_map, stream,
                       params.on_quantum_yield, params.should_cancel, err_out,
                       false,
                       params.return_prompt_logprobs ? &out.prompt_logprobs : nullptr,
                       params.prompt_top_logprobs, &has_prev_norm, &prev_norm_bf16,
                       params.return_logprobs ? &last_lse : nullptr))
      return false;
    if (params.should_cancel && params.should_cancel()) {
      out.finish_reason = "interrupted";
      return true;
    }
  }
  out.prefill_ms = elapsed_ms(t_prefill0);

  if (params.max_tokens == 0u) {
    out.finish_reason = "length";
    return true;
  }

  // ── Decode Loop (DSpark-15 + Dual-SAM Copy Drafter + Graphed K=1..15) ──
  const auto t_dec0 = std::chrono::steady_clock::now();
  auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);
  std::uint64_t rng = (params.seed != 0u) ? params.seed : 0x9E3779B97F4A7C15ull;

  const bool eff_start_thinking = !params.raw_completion && start_in_thinking;
  MiniCpmoToolChoiceState tc_state(
      params.raw_completion ? inkling::ToolChoiceMode::Auto : params.tool_choice_mode,
      params.forced_tool_name, tok_, eff_start_thinking, params.skip_thinking);
  bool in_thinking = eff_start_thinking;
  bool forced_think_close = false;
  std::uint32_t think_toks = 0u;
  bool hit_stop = false;
  bool cancelled = false;

  copy_drafter_.reset(prompt_ids);

  auto emit_token = [&](std::uint32_t tok_id, const TokenLogprob* lp) -> bool {
    out.generated_ids.push_back(tok_id);
    copy_drafter_.push(tok_id);
    if (params.return_logprobs && lp != nullptr) {
      out.token_logprobs.push_back(*lp);
    }
    if (!params.raw_completion && in_thinking) {
      ++think_toks;
      if (tok_id == tok_.think_close_id()) {
        in_thinking = false;
        tc_state.on_thinking_closed();
      }
    }
    if (!params.ignore_eos && tok_.is_stop_id(tok_id)) {
      hit_stop = true;
      return false;
    }
    std::string piece = tok_.decode_token(tok_id, false);
    if (forced_think_close && !in_thinking && tok_id != tok_.think_close_id() &&
        !tok_.is_stop_id(tok_id)) {
      for (unsigned char ch : piece) {
        if (!std::isspace(ch)) {
          forced_think_close = false;
          break;
        }
      }
    }
    const std::size_t prev_len = out.raw_output.size();
    out.raw_output += piece;
    const bool matched_stop =
        check_and_trim_stop_sequence(out.raw_output, prev_len, params.stop_sequences, piece);
    if (!piece.empty() || !matched_stop) {
      if (params.on_token_lp) {
        if (!params.on_token_lp(tok_id, piece, lp)) {
          cancelled = true;
          return false;
        }
      } else if (params.on_token && !params.on_token(tok_id, piece)) {
        cancelled = true;
        return false;
      }
    }
    if (matched_stop) {
      hit_stop = true;
      return false;
    }
    return out.generated_ids.size() < params.max_tokens;
  };

  // First token sampled from prefill's last-row Top-K
  std::uint32_t next_tok = 0u;
  if (!tc_state.next_forced_token(next_tok)) {
    next_tok = sample_from_topk(hp->topk, params, out.generated_ids, &tc_state, in_thinking, rng);
    next_tok = tc_state.intercept_sampled_token(next_tok, in_thinking);
  }
  TokenLogprob lp0;
  const TokenLogprob* lp0_ptr = nullptr;
  if (params.return_logprobs) {
    lp0 = build_token_logprob(next_tok, last_lse, hp->topk, params.top_logprobs, stream);
    lp0_ptr = &lp0;
  }
  bool keep_going = emit_token(next_tok, lp0_ptr);

  // Use DSpark-15 speculative decoding when enabled, greedy (temp <= 0.01), and no active forced seq
  const bool can_spec =
      dspark_.loaded() && !params.disable_dspark && !params.return_logprobs &&
      params.stop_sequences.empty() && params.temperature <= 0.01f &&
      params.logit_bias.empty() && params.repetition_penalty == 1.0f &&
      params.presence_penalty == 0.0f && params.frequency_penalty == 0.0f &&
      (params.raw_completion || params.tool_choice_mode == inkling::ToolChoiceMode::Auto);

  MiniCpmoDsparkDrafter::Q2LmHeadView q2_view{d_q2_codes_, d_q2_scales_, d_q2_row_max_,
                                              d_q2_cand_count_, d_q2_cand_ids_};

  std::uint32_t verify_k_sum = 0u;

  while (keep_going && bk.seq_len + 1u < bk.max_ctx) {
    if (params.should_cancel && params.should_cancel()) {
      cancelled = true;
      break;
    }
    if (params.on_quantum_yield) params.on_quantum_yield();

    const std::uint32_t rem_budget =
        params.max_tokens - static_cast<std::uint32_t>(out.generated_ids.size());
    const std::uint32_t rem_ctx = bk.max_ctx - bk.seq_len;
    std::uint32_t max_k =
        std::min({MiniCpmoDsparkDrafter::kVerifyBlockSize, rem_budget + 1u, rem_ctx});
    if (in_thinking && params.thinking_token_budget > 0u) {
      const std::uint32_t rem_th = (think_toks < params.thinking_token_budget)
                                       ? (params.thinking_token_budget - think_toks)
                                       : 1u;
      max_k = std::min(max_k, rem_th);
    }
    const bool min_tok_blocking =
        (!params.ignore_eos &&
         ((params.min_tokens > 0u && out.generated_ids.size() < params.min_tokens) ||
          forced_think_close));

    if (can_spec && !min_tok_blocking && max_k >= 3u) {
      std::uint32_t block[MiniCpmoDsparkDrafter::kVerifyBlockSize]{};
      float conf[MiniCpmoDsparkDrafter::kVerifyBlockSize]{};
      std::uint32_t verify_k = 0u;
      bool used_copy = false;

      // 1. Try zero-GPU-cost Dual-SAM Copy Drafter first!
      const std::uint32_t copy_k = copy_drafter_.propose(next_tok, max_k, block);
      if (copy_k >= get_copy_min_k()) {
        verify_k = copy_k;
        used_copy = true;
        ++out.copy_steps;
      } else {
        // 2. Run CUDA-graphed DSpark-15 drafter (~1.3 ms for 14 drafts!)
        const auto tp0 = std::chrono::steady_clock::now();
        if (!dspark_.propose(bank, next_tok, bk.seq_len, embed_tokens_, lm_head_w_,
                             lm_head_row_scales_, cfg_.lm_head_is_fp8, &q2_view, d_logits_, block,
                             conf, stream, err_out))
          return false;
        out.dspark_propose_ms += elapsed_ms(tp0);
        verify_k = (params.dspark_verify_rows >= 2u)
                       ? std::min(params.dspark_verify_rows, max_k)
                       : MiniCpmoDsparkDrafter::choose_verify_k(conf, max_k,
                                                                params.dspark_conf_threshold,
                                                                bk.seq_len);
      }

      // 3. Target verify `verify_k` tokens in ONE CUDA-graphed forward pass!
      const auto tv0 = std::chrono::steady_clock::now();
      const std::uint32_t supp = tc_state.step_suppress_token(in_thinking);
      if (!run_decode_or_verify_step(bank, block, verify_k, true, supp, stream, err_out))
        return false;
      out.dspark_verify_ms += elapsed_ms(tv0);

      // 4. Lossless exact greedy verification
      std::uint32_t accepted_drafts = 0u;
      std::uint32_t bonus_tok = hp->topk[0].idx;
      for (std::uint32_t r = 0u; r < verify_k; ++r) {
        const std::uint32_t target_tok = hp->topk[r * kTopKCap].idx;
        if (r + 1u < verify_k && target_tok == block[r + 1u]) {
          ++accepted_drafts;
        } else {
          bonus_tok = target_tok;
          break;
        }
      }
      const std::uint32_t committed = accepted_drafts + 1u;  // anchor + accepted_drafts
      if (used_copy) copy_drafter_.observe_result(accepted_drafts);

      // Feed committed target taps into DSpark's ring KV before advancing seq_len!
      if (!dspark_.append_context(bank, d_dspark_taps_, committed, bk.seq_len, stream, err_out))
        return false;

      bk.seq_len += committed;
      bk.rope_pos += committed;
      if (!use_bf16_attn_) bk.fp8_valid_len = bk.seq_len;
      bk.pending_gdn_commit = committed;  // Fused into NEXT verify step at ZERO extra launch cost!
      bk.cached_tokens.insert(bk.cached_tokens.end(), block, block + committed);

      ++out.spec_steps;
      out.spec_accepted_tokens += committed;
      verify_k_sum += verify_k;

      for (std::uint32_t j = 0u; j < accepted_drafts && keep_going; ++j) {
        keep_going = emit_token(block[1u + j], nullptr);
      }
      if (keep_going) {
        next_tok = bonus_tok;
        keep_going = emit_token(next_tok, nullptr);
      }
      continue;
    }

    // ── Serial K=1 CUDA-graphed (or exact-logprob) decode step ──
    std::uint32_t supp = tc_state.step_suppress_token(in_thinking);
    if (supp == 0xFFFFFFFFu && min_tok_blocking) supp = tok_.im_end_id();
    float step_lse = 0.0f;
    if (!run_decode_or_verify_step(bank, &next_tok, 1u, false, supp, stream, err_out,
                                   params.return_logprobs,
                                   params.return_logprobs ? &step_lse : nullptr))
      return false;

    if (dspark_.loaded() && !params.disable_dspark && !params.return_logprobs) {
      if (!dspark_.append_context(bank, d_dspark_taps_, 1u, bk.seq_len, stream, err_out))
        return false;
    }
    bk.seq_len += 1u;
    bk.rope_pos += 1u;
    if (!use_bf16_attn_) bk.fp8_valid_len = bk.seq_len;
    bk.cached_tokens.push_back(next_tok);

    std::uint32_t forced = 0u;
    if (!params.raw_completion && in_thinking && params.thinking_token_budget > 0u &&
        think_toks >= params.thinking_token_budget) {
      next_tok = tok_.think_close_id();
      forced_think_close = true;
    } else if (tc_state.next_forced_token(forced)) {
      next_tok = forced;
    } else {
      next_tok = sample_from_topk(hp->topk, params, out.generated_ids, &tc_state, in_thinking, rng,
                                  !params.ignore_eos && forced_think_close);
      next_tok = tc_state.intercept_sampled_token(next_tok, in_thinking);
    }
    TokenLogprob step_lp;
    const TokenLogprob* step_lp_ptr = nullptr;
    if (params.return_logprobs) {
      step_lp = build_token_logprob(next_tok, step_lse, hp->topk, params.top_logprobs, stream);
      step_lp_ptr = &step_lp;
    }
    keep_going = emit_token(next_tok, step_lp_ptr);
  }

  flush_pending_gdn_commit(bank, stream);

  out.decode_ms = elapsed_ms(t_dec0);
  out.completion_tokens = static_cast<std::uint32_t>(out.generated_ids.size());
  out.tok_per_sec =
      (out.decode_ms > 0.0) ? (static_cast<double>(out.completion_tokens) * 1000.0 / out.decode_ms)
                            : 0.0;
  if (out.spec_steps > 0u) {
    out.spec_avg_accept =
        static_cast<double>(out.spec_accepted_tokens) / static_cast<double>(out.spec_steps);
    out.spec_avg_verify_k =
        static_cast<double>(verify_k_sum) / static_cast<double>(out.spec_steps);
  }

  if (params.raw_completion) {
    out.thinking.clear();
    out.tool_calls.clear();
    out.content = out.raw_output;
    if (cancelled) out.finish_reason = "interrupted";
    else if (hit_stop) out.finish_reason = "stop";
    else out.finish_reason = "length";
  } else {
    parse_minicpmo_turn(out.raw_output, start_in_thinking, out.thinking, out.content,
                        out.tool_calls,
                        params.tool_schema_jsons.empty() ? nullptr : &params.tool_schema_jsons,
                        params.request_id);
    if (cancelled) {
      out.finish_reason = "interrupted";
    } else if (!out.tool_calls.empty()) {
      out.finish_reason = "tool_calls";
    } else if (hit_stop) {
      out.finish_reason = "stop";
    } else {
      out.finish_reason = "length";
    }
  }
  return true;
#endif
}

std::uint32_t MiniCpmoEngine::bank_max_ctx(int bank) const noexcept {
  if (bank < 0 || bank >= num_banks_) return 0u;
  return banks_[bank].max_ctx;
}

std::size_t MiniCpmoEngine::bank_prefix_match_len(
    int bank, const std::vector<std::uint32_t>& prompt_ids,
    std::string_view cache_salt) const noexcept {
  if (bank < 0 || bank >= num_banks_ || prompt_ids.size() <= 1u) return 0u;
  const auto& bk = banks_[bank];
  const std::size_t max_match = prompt_ids.size() - 1u;
  auto is_exact = [&](const std::vector<std::uint32_t>& cand,
                      std::string_view cand_salt) -> bool {
    if (cand_salt != cache_salt) return false;
    if (cand.empty() || cand.size() > max_match) return false;
    return std::equal(cand.begin(), cand.end(), prompt_ids.begin());
  };
  std::size_t best = is_exact(bk.cached_tokens, bk.cache_salt) ? bk.cached_tokens.size() : 0u;
  for (const auto& ck : bk.checkpoints) {
    if (is_exact(ck.tokens, ck.cache_salt) && ck.tokens.size() > best) best = ck.tokens.size();
  }
  return best;
}

bool MiniCpmoEngine::decode_chat_media(const std::vector<ChatMessage>& messages,
                                       DecodedChatMedia& media_out, std::string* err_out) {
  media_out.images.clear();
  media_out.audios.clear();
  for (const auto& m : messages) {
    for (const auto& p : m.parts) {
      if (p.kind == ContentPart::Kind::Image && !p.media_url.empty()) {
        DecodedChatMedia::OwnedImage oi;
        if (!decode_image_uri_or_path(p.media_url, oi.width, oi.height, oi.rgb, err_out))
          return false;
        media_out.images.push_back(std::move(oi));
      } else if (p.kind == ContentPart::Kind::Audio && !p.media_url.empty()) {
        std::vector<float> pcm;
        if (!decode_audio_uri_or_path(p.media_url, pcm, err_out)) return false;
        media_out.audios.push_back(std::move(pcm));
      }
    }
  }
  return true;
}

bool MiniCpmoEngine::prepare_raw_prompt(std::string_view prompt, PreparedPrompt& prep_out,
                                        std::string* err_out, bool add_special_tokens) const {
  prep_out = PreparedPrompt{};
  prep_out.prompt_ids = tok_.encode(prompt, add_special_tokens);
  if (prep_out.prompt_ids.empty()) {
    if (err_out) *err_out = "MiniCPM-o prompt produced empty tokens";
    return false;
  }
  return true;
}

bool MiniCpmoEngine::prepare_token_ids_prompt(const std::vector<std::uint32_t>& ids,
                                              PreparedPrompt& prep_out,
                                              std::string* err_out) const {
  prep_out = PreparedPrompt{};
  if (ids.empty()) {
    if (err_out) *err_out = "MiniCPM-o token-ID prompt is empty";
    return false;
  }
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] >= cfg_.vocab_size) {
      if (err_out) {
        *err_out = "Token ID " + std::to_string(ids[i]) + " at index " + std::to_string(i) +
                   " exceeds vocab_size (" + std::to_string(cfg_.vocab_size) + ")";
      }
      return false;
    }
  }
  prep_out.prompt_ids = ids;
  return true;
}

bool MiniCpmoEngine::prepare_chat_prompt(const std::vector<ChatMessage>& messages,
                                         const DecodedChatMedia* pre_decoded,
                                         const GenerateParams& params, PreparedPrompt& prep_out,
                                         void* stream, std::string* err_out) {
  prep_out = PreparedPrompt{};
  std::vector<std::size_t> ckpt_segs;
  const bool enable_th = params.enable_thinking && !params.skip_thinking;
  prep_out.start_in_thinking = enable_th;
  auto segs = build_minicpmo_chat_segments(messages, params.tool_schema_jsons, enable_th, true,
                                           params.use_tts_template, &ckpt_segs);

  DecodedChatMedia local_media;
  const DecodedChatMedia* media = pre_decoded;
  if (!media && params.images.empty() && params.audios.empty()) {
    if (!decode_chat_media(messages, local_media, err_out)) return false;
    media = &local_media;
  }

  struct ImgRef {
    const std::uint8_t* rgb{nullptr};
    std::uint32_t w{0};
    std::uint32_t h{0};
  };
  struct AudRef {
    const float* pcm{nullptr};
    std::size_t len{0};
  };
  std::vector<ImgRef> img_refs;
  std::vector<AudRef> aud_refs;
  if (!params.images.empty()) {
    for (const auto& img : params.images) img_refs.push_back({img.rgb, img.width, img.height});
  } else if (media) {
    for (const auto& oi : media->images) img_refs.push_back({oi.rgb.data(), oi.width, oi.height});
  }
  if (!params.audios.empty()) {
    for (const auto& a : params.audios) aud_refs.push_back({a.pcm_16k, a.num_samples});
  } else if (media) {
    for (const auto& a : media->audios) aud_refs.push_back({a.data(), a.size()});
  }

  if (img_refs.empty() && aud_refs.empty()) {
    prep_out.prompt_ids = tokenize_minicpmo_segments(tok_, segs, &ckpt_segs, &prep_out.ckpt_lens);
    if (prep_out.prompt_ids.empty()) {
      if (err_out) *err_out = "MiniCPM-o chat produced empty token sequence";
      return false;
    }
    return true;
  }

#if !GLITTER_HAS_CUDA
  (void)stream;
  if (err_out) *err_out = "Multimodal MiniCPM-o chat requires CUDA";
  return false;
#else
  auto s = static_cast<cudaStream_t>(stream);
  struct EncImg {
    CanvasImageSpec spec;
    std::uint32_t feat_off{0};
    std::uint32_t total_toks{0};
  };
  struct EncAud {
    std::uint32_t feat_off{0};
    std::uint32_t total_toks{0};
  };
  std::vector<EncImg> enc_imgs;
  std::vector<EncAud> enc_auds;
  std::vector<std::vector<std::uint8_t>> staged_blocks;
  std::uint32_t total_mm_toks = 0u;

  if (!img_refs.empty()) {
    if (!vision_.loaded()) {
      if (err_out) *err_out = "MiniCPM-o vision encoder not loaded";
      return false;
    }
    const auto tv0 = std::chrono::steady_clock::now();
    for (const auto& ir : img_refs) {
      const void* d_vis = nullptr;
      std::uint32_t n_tok = 0u;
      CanvasImageSpec spec;
      if (!vision_.encode_rgb_hd(ir.rgb, ir.w, ir.h, params.vision_max_slice_nums, d_vis, n_tok,
                                 spec, stream, err_out))
        return false;
      std::vector<std::uint8_t> blk(static_cast<std::size_t>(n_tok) * cfg_.hidden_size * 2u);
      cudaMemcpyAsync(blk.data(), d_vis, blk.size(), cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
      enc_imgs.push_back(EncImg{spec, total_mm_toks, n_tok});
      total_mm_toks += n_tok;
      staged_blocks.push_back(std::move(blk));
    }
    prep_out.vision_ms = elapsed_ms(tv0);
  }
  if (!aud_refs.empty()) {
    if (!audio_.loaded()) {
      if (err_out) *err_out = "MiniCPM-o audio encoder not loaded";
      return false;
    }
    const auto ta0 = std::chrono::steady_clock::now();
    for (const auto& ar : aud_refs) {
      const void* d_aud = nullptr;
      std::uint32_t n_tok = 0u;
      if (!audio_.encode_pcm_16k(ar.pcm, ar.len, false, d_aud, n_tok, stream, err_out))
        return false;
      if (n_tok > 0u) {
        std::vector<std::uint8_t> blk(static_cast<std::size_t>(n_tok) * cfg_.hidden_size * 2u);
        cudaMemcpyAsync(blk.data(), d_aud, blk.size(), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        enc_auds.push_back(EncAud{total_mm_toks, n_tok});
        total_mm_toks += n_tok;
        staged_blocks.push_back(std::move(blk));
      } else {
        enc_auds.push_back(EncAud{total_mm_toks, 0u});
      }
    }
    prep_out.audio_ms = elapsed_ms(ta0);
  }

  if (total_mm_toks > 0u) {
    prep_out.mm_feats_host_bf16.resize(static_cast<std::size_t>(total_mm_toks) * cfg_.hidden_size *
                                       2u);
    std::size_t off = 0u;
    for (const auto& blk : staged_blocks) {
      std::memcpy(prep_out.mm_feats_host_bf16.data() + off, blk.data(), blk.size());
      off += blk.size();
    }
  }

  CanvasStreamPositions canvas;
  std::size_t img_cursor = 0u, aud_cursor = 0u;
  auto push_text_str = [&](std::string_view sv, bool allow_sp) {
    if (sv.empty()) return;
    const auto toks = tok_.encode(sv, allow_sp);
    prep_out.prompt_ids.insert(prep_out.prompt_ids.end(), toks.begin(), toks.end());
    prep_out.mm_map.insert(prep_out.mm_map.end(), toks.size(), -1);
    canvas.emit_text(static_cast<std::uint32_t>(toks.size()), prep_out.canvas_pos);
  };
  auto push_single = [&](std::uint32_t id, std::int32_t mm_idx) {
    prep_out.prompt_ids.push_back(id);
    prep_out.mm_map.push_back(mm_idx);
  };

  constexpr std::string_view kImgPh = "(<image>./</image>)";
  constexpr std::string_view kAudPh = "<audio>./</audio>";

  for (std::size_t si = 0; si < segs.size(); ++si) {
    for (std::size_t ci : ckpt_segs) {
      if (ci == si) prep_out.ckpt_lens.push_back(static_cast<std::uint32_t>(prep_out.prompt_ids.size()));
    }
    const auto& seg = segs[si];
    if (seg.allow_special) {
      push_text_str(seg.text, true);
      continue;
    }
    std::string_view sv = seg.text;
    std::size_t pos = 0u;
    while (pos < sv.size()) {
      const auto p_img = sv.find(kImgPh, pos);
      const auto p_aud = sv.find(kAudPh, pos);
      const auto p_next = std::min(p_img, p_aud);
      if (p_next == std::string_view::npos) {
        push_text_str(sv.substr(pos), false);
        break;
      }
      if (p_next > pos) push_text_str(sv.substr(pos, p_next - pos), false);
      if (p_next == p_img) {
        if (img_cursor < enc_imgs.size()) {
          const auto& ei = enc_imgs[img_cursor++];
          push_text_str("(", false);
          canvas.emit_image(ei.spec, prep_out.canvas_pos);
          std::uint32_t f_idx = ei.feat_off;
          if (tok_.image_start_id() != 0xFFFFFFFFu) push_single(tok_.image_start_id(), -1);
          for (std::uint32_t k = 0u; k < ei.spec.thumb_tokens; ++k)
            push_single(tok_.unk_id(), static_cast<std::int32_t>(f_idx++));
          if (tok_.image_end_id() != 0xFFFFFFFFu) push_single(tok_.image_end_id(), -1);
          if (ei.spec.num_slices() > 0u) {
            for (std::uint32_t gr = 0u; gr < ei.spec.rows; ++gr) {
              for (std::uint32_t gc = 0u; gc < ei.spec.cols; ++gc) {
                if (tok_.slice_start_id() != 0xFFFFFFFFu) push_single(tok_.slice_start_id(), -1);
                for (std::uint32_t k = 0u; k < ei.spec.slice_tokens; ++k)
                  push_single(tok_.unk_id(), static_cast<std::int32_t>(f_idx++));
                if (tok_.slice_end_id() != 0xFFFFFFFFu) push_single(tok_.slice_end_id(), -1);
              }
              if (gr + 1u < ei.spec.rows) push_single(tok_.newline_id(), -1);
            }
          }
          push_text_str(")", false);
        } else {
          push_text_str(kImgPh, false);
        }
        pos = p_next + kImgPh.size();
      } else {
        if (aud_cursor < enc_auds.size()) {
          const auto& ea = enc_auds[aud_cursor++];
          const std::uint32_t a_tok = (tok_.audio_placeholder_id() != 0xFFFFFFFFu)
                                          ? tok_.audio_placeholder_id()
                                          : tok_.unk_id();
          for (std::uint32_t k = 0u; k < ea.total_toks; ++k) {
            push_single(a_tok, static_cast<std::int32_t>(ea.feat_off + k));
          }
          canvas.emit_text(ea.total_toks, prep_out.canvas_pos);
        } else {
          push_text_str(kAudPh, false);
        }
        pos = p_next + kAudPh.size();
      }
    }
  }
  for (std::size_t ci : ckpt_segs) {
    if (ci == segs.size())
      prep_out.ckpt_lens.push_back(static_cast<std::uint32_t>(prep_out.prompt_ids.size()));
  }
  prep_out.has_canvas_pos = !enc_imgs.empty();
  if (prep_out.prompt_ids.empty()) {
    if (err_out) *err_out = "MiniCPM-o multimodal chat produced empty token sequence";
    return false;
  }
  return true;
#endif
}

bool MiniCpmoEngine::emit_active_token(ActiveGenState& st, std::uint32_t tok_id,
                                       const TokenLogprob* lp) {
  st.out.generated_ids.push_back(tok_id);
  st.copy_drafter.push(tok_id);
  if (st.params.return_logprobs && lp != nullptr) {
    st.out.token_logprobs.push_back(*lp);
  }
  if (!st.params.raw_completion && st.in_thinking) {
    ++st.think_toks;
    if (tok_id == tok_.think_close_id()) {
      st.in_thinking = false;
      if (st.tc_state) st.tc_state->on_thinking_closed();
    }
  }
  if (!st.params.ignore_eos && tok_.is_stop_id(tok_id)) {
    st.hit_stop = true;
    return false;
  }
  std::string piece = tok_.decode_token(tok_id, false);
  if (st.forced_think_close && !st.in_thinking && tok_id != tok_.think_close_id() &&
      !tok_.is_stop_id(tok_id)) {
    for (unsigned char ch : piece) {
      if (!std::isspace(ch)) {
        st.forced_think_close = false;
        break;
      }
    }
  }
  const std::size_t prev_len = st.out.raw_output.size();
  st.out.raw_output += piece;
  const bool matched_stop =
      check_and_trim_stop_sequence(st.out.raw_output, prev_len, st.params.stop_sequences, piece);
  if (!piece.empty() || !matched_stop) {
    if (st.params.on_token_lp) {
      if (!st.params.on_token_lp(tok_id, piece, lp)) {
        st.cancelled = true;
        return false;
      }
    } else if (st.params.on_token && !st.params.on_token(tok_id, piece)) {
      st.cancelled = true;
      return false;
    }
  }
  if (matched_stop) {
    st.hit_stop = true;
    return false;
  }
  return st.out.generated_ids.size() < st.params.max_tokens;
}

bool MiniCpmoEngine::begin_active_gen(int bank, PreparedPrompt&& prep, const GenerateParams& params,
                                      ActiveGenState& st, void* stream, std::string* err_out) {
  if (!loaded_) {
    if (err_out) *err_out = "MiniCpmoEngine not loaded";
    return false;
  }
  if (bank < 0 || bank >= num_banks_) {
    if (err_out) *err_out = "MiniCpmoEngine invalid KV bank";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)prep;
  (void)params;
  (void)st;
  (void)stream;
  if (err_out) *err_out = "MiniCpmoEngine requires CUDA backend";
  return false;
#else
  auto& bk = banks_[bank];
  if (prep.prompt_ids.size() > bk.max_ctx) {
    if (err_out) {
      *err_out = "MiniCpmoEngine prompt (" + std::to_string(prep.prompt_ids.size()) +
                 " tokens) exceeds bank " + std::to_string(bank) + " max_ctx (" +
                 std::to_string(bk.max_ctx) + ")";
    }
    return false;
  }

  st.bank = bank;
  st.phase = ActiveGenState::Phase::Prefill;
  st.prep = std::move(prep);
  st.params = params;
  st.out = GenerateResult{};
  st.out.kv_bank = bank;
  st.out.prompt_tokens = static_cast<std::uint32_t>(st.prep.prompt_ids.size());
  st.out.vision_ms = st.prep.vision_ms;
  st.out.audio_ms = st.prep.audio_ms;
  st.t_prefill0 = std::chrono::steady_clock::now();
  st.has_prev_chunk_norm = false;
  st.prev_chunk_last_norm_bf16.clear();
  st.last_lse = 0.0f;

  if (st.params.return_prompt_logprobs) {
    st.out.prompt_logprobs.reserve(st.prep.prompt_ids.size());
  }

  if (!st.prep.mm_feats_host_bf16.empty()) {
    if (cudaMalloc(&st.d_mm_feats, st.prep.mm_feats_host_bf16.size()) != cudaSuccess) {
      if (err_out) *err_out = "MiniCpmoEngine cudaMalloc multimodal features failed";
      return false;
    }
    cudaMemcpyAsync(st.d_mm_feats, st.prep.mm_feats_host_bf16.data(),
                    st.prep.mm_feats_host_bf16.size(), cudaMemcpyHostToDevice,
                    static_cast<cudaStream_t>(stream));
  }

  try_restore_best_prefix(bank, st.prep.prompt_ids, st.params.cache_salt,
                          st.params.return_prompt_logprobs, stream);
  st.out.cached_tokens = bk.seq_len;
  st.prefill_cur = bk.seq_len;
  const std::uint32_t total = static_cast<std::uint32_t>(st.prep.prompt_ids.size());
  const bool use_inline_ne =
      allow_inline_near_end() && gdn_h_bf16_ && !st.prep.has_canvas_pos &&
      (bk.rope_pos == bk.seq_len);
  st.prep.ckpt_lens = augment_prefix_checkpoints(&st.prep.ckpt_lens, total,
                                                 st.params.return_prompt_logprobs, use_inline_ne);
  st.next_ckpt_idx = 0u;
  while (st.next_ckpt_idx < st.prep.ckpt_lens.size() &&
         st.prep.ckpt_lens[st.next_ckpt_idx] <= st.prefill_cur) {
    ++st.next_ckpt_idx;
  }
  st.want_dspark_ctx = dspark_.loaded() && !st.params.disable_dspark &&
                       !st.params.return_logprobs && st.params.max_tokens > 1u;
  return true;
#endif
}

bool MiniCpmoEngine::step_active_prefill(ActiveGenState& st, std::uint32_t chunk_sz, void* stream,
                                         std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)st;
  (void)chunk_sz;
  (void)stream;
  if (err_out) *err_out = "CUDA disabled";
  return false;
#else
  if (st.phase != ActiveGenState::Phase::Prefill) return true;
  if (st.params.should_cancel && st.params.should_cancel()) {
    st.cancelled = true;
    st.phase = ActiveGenState::Phase::Done;
    return true;
  }

  auto& bk = banks_[st.bank];
  const std::uint32_t total = static_cast<std::uint32_t>(st.prep.prompt_ids.size());
  const std::uint32_t eff_chunk =
      std::clamp((chunk_sz > 0u) ? chunk_sz : cfg_.prefill_chunk, 128u, cfg_.prefill_chunk);

  if (st.prefill_cur < total) {
    std::uint32_t target = total;
    bool hit_ckpt = false;
    if (st.next_ckpt_idx < st.prep.ckpt_lens.size() &&
        st.prep.ckpt_lens[st.next_ckpt_idx] < total) {
      target = st.prep.ckpt_lens[st.next_ckpt_idx];
      hit_ckpt = true;
    }
    const std::uint32_t step_end = std::min(target, st.prefill_cur + eff_chunk);
    const bool is_final = (step_end == total);
    if (!prefill_range(st.bank, st.prep.prompt_ids, st.prefill_cur, step_end - st.prefill_cur,
                       eff_chunk, is_final && st.params.max_tokens > 0u, st.want_dspark_ctx,
                       st.prep.has_canvas_pos ? &st.prep.canvas_pos : nullptr, st.d_mm_feats,
                       st.prep.mm_map.empty() ? nullptr : &st.prep.mm_map, stream, nullptr,
                       st.params.should_cancel, err_out, false,
                       st.params.return_prompt_logprobs ? &st.out.prompt_logprobs : nullptr,
                       st.params.prompt_top_logprobs, &st.has_prev_chunk_norm,
                       &st.prev_chunk_last_norm_bf16,
                       (is_final && st.params.return_logprobs) ? &st.last_lse : nullptr))
      return false;
    if (st.params.should_cancel && st.params.should_cancel()) {
      st.cancelled = true;
      st.phase = ActiveGenState::Phase::Done;
      return true;
    }
    st.prefill_cur = step_end;
    if (hit_ckpt && step_end == target) {
      save_prefix_checkpoint(st.bank, stream);
      ++st.next_ckpt_idx;
    }
    if (!is_final) return true;  // Yield to scheduler before next prefill chunk!
  }

  // Prefill complete! Free multimodal staging buffer and sample first token immediately.
  if (st.d_mm_feats) {
    cudaFree(st.d_mm_feats);
    st.d_mm_feats = nullptr;
  }
  st.prev_chunk_last_norm_bf16.clear();
  st.prev_chunk_last_norm_bf16.shrink_to_fit();
  st.out.prefill_ms = elapsed_ms(st.t_prefill0);

  if (st.params.max_tokens == 0u) {
    st.phase = ActiveGenState::Phase::Done;
    return true;
  }

  st.t_dec0 = std::chrono::steady_clock::now();
  st.rng = (st.params.seed != 0u) ? st.params.seed : 0x9E3779B97F4A7C15ull;
  const bool eff_start_thinking = !st.params.raw_completion && st.prep.start_in_thinking;
  st.tc_state = std::make_unique<MiniCpmoToolChoiceState>(
      st.params.raw_completion ? inkling::ToolChoiceMode::Auto : st.params.tool_choice_mode,
      st.params.forced_tool_name, tok_, eff_start_thinking, st.params.skip_thinking);
  st.in_thinking = eff_start_thinking;
  st.forced_think_close = false;
  st.think_toks = 0u;
  st.copy_drafter.reset(st.prep.prompt_ids);
  st.can_spec = dspark_.loaded() && !st.params.disable_dspark && !st.params.return_logprobs &&
                st.params.stop_sequences.empty() && st.params.temperature <= 0.01f &&
                st.params.logit_bias.empty() && st.params.repetition_penalty == 1.0f &&
                st.params.presence_penalty == 0.0f && st.params.frequency_penalty == 0.0f &&
                (st.params.raw_completion ||
                 st.params.tool_choice_mode == inkling::ToolChoiceMode::Auto);

  auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);
  std::uint32_t tok0 = 0u;
  if (!st.tc_state->next_forced_token(tok0)) {
    tok0 = sample_from_topk(hp->topk, st.params, st.out.generated_ids, st.tc_state.get(),
                            st.in_thinking, st.rng);
    tok0 = st.tc_state->intercept_sampled_token(tok0, st.in_thinking);
  }
  st.next_tok = tok0;
  TokenLogprob lp0;
  const TokenLogprob* lp0_ptr = nullptr;
  if (st.params.return_logprobs) {
    lp0 = build_token_logprob(tok0, st.last_lse, hp->topk, st.params.top_logprobs, stream);
    lp0_ptr = &lp0;
  }
  const bool keep = emit_active_token(st, st.next_tok, lp0_ptr);
  if (!keep || bk.seq_len + 1u >= bk.max_ctx) {
    st.phase = ActiveGenState::Phase::Done;
  } else {
    st.phase = ActiveGenState::Phase::Decode;
  }
  return true;
#endif
}

bool MiniCpmoEngine::step_active_decode_single(ActiveGenState& st, void* stream,
                                               std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)st;
  (void)stream;
  if (err_out) *err_out = "CUDA disabled";
  return false;
#else
  if (st.phase != ActiveGenState::Phase::Decode) return true;
  if (st.params.should_cancel && st.params.should_cancel()) {
    st.cancelled = true;
    st.phase = ActiveGenState::Phase::Done;
    return true;
  }
  auto& bk = banks_[st.bank];
  if (bk.seq_len + 1u >= bk.max_ctx) {
    st.phase = ActiveGenState::Phase::Done;
    return true;
  }
  auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);
  const std::uint32_t rem_budget =
      st.params.max_tokens - static_cast<std::uint32_t>(st.out.generated_ids.size());
  const std::uint32_t rem_ctx = bk.max_ctx - bk.seq_len;
  std::uint32_t max_k =
      std::min({MiniCpmoDsparkDrafter::kVerifyBlockSize, rem_budget + 1u, rem_ctx});
  if (st.in_thinking && st.params.thinking_token_budget > 0u) {
    const std::uint32_t rem_th = (st.think_toks < st.params.thinking_token_budget)
                                     ? (st.params.thinking_token_budget - st.think_toks)
                                     : 1u;
    max_k = std::min(max_k, rem_th);
  }
  const bool min_tok_blocking =
      (!st.params.ignore_eos &&
       ((st.params.min_tokens > 0u && st.out.generated_ids.size() < st.params.min_tokens) ||
        st.forced_think_close));

  if (st.can_spec && !min_tok_blocking && max_k >= 3u) {
    std::uint32_t block[MiniCpmoDsparkDrafter::kVerifyBlockSize]{};
    float conf[MiniCpmoDsparkDrafter::kVerifyBlockSize]{};
    std::uint32_t verify_k = 0u;
    bool used_copy = false;

    const std::uint32_t copy_k = st.copy_drafter.propose(st.next_tok, max_k, block);
    if (copy_k >= get_copy_min_k()) {
      verify_k = copy_k;
      used_copy = true;
      ++st.out.copy_steps;
    } else {
      MiniCpmoDsparkDrafter::Q2LmHeadView q2_view{d_q2_codes_, d_q2_scales_, d_q2_row_max_,
                                                  d_q2_cand_count_, d_q2_cand_ids_};
      const auto tp0 = std::chrono::steady_clock::now();
      if (!dspark_.propose(st.bank, st.next_tok, bk.seq_len, embed_tokens_, lm_head_w_,
                           lm_head_row_scales_, cfg_.lm_head_is_fp8, &q2_view, d_logits_, block,
                           conf, stream, err_out))
        return false;
      st.out.dspark_propose_ms += elapsed_ms(tp0);
      verify_k = (st.params.dspark_verify_rows >= 2u)
                     ? std::min(st.params.dspark_verify_rows, max_k)
                     : MiniCpmoDsparkDrafter::choose_verify_k(conf, max_k,
                                                              st.params.dspark_conf_threshold,
                                                              bk.seq_len);
    }

    const auto tv0 = std::chrono::steady_clock::now();
    const std::uint32_t supp = st.tc_state->step_suppress_token(st.in_thinking);
    if (!run_decode_or_verify_step(st.bank, block, verify_k, true, supp, stream, err_out))
      return false;
    st.out.dspark_verify_ms += elapsed_ms(tv0);

    std::uint32_t accepted_drafts = 0u;
    std::uint32_t bonus_tok = hp->topk[0].idx;
    for (std::uint32_t r = 0u; r < verify_k; ++r) {
      const std::uint32_t target_tok = hp->topk[r * kTopKCap].idx;
      if (r + 1u < verify_k && target_tok == block[r + 1u]) {
        ++accepted_drafts;
      } else {
        bonus_tok = target_tok;
        break;
      }
    }
    const std::uint32_t committed = accepted_drafts + 1u;
    if (used_copy) st.copy_drafter.observe_result(accepted_drafts);
    if (!dspark_.append_context(st.bank, d_dspark_taps_, committed, bk.seq_len, stream, err_out))
      return false;

    bk.seq_len += committed;
    bk.rope_pos += committed;
    if (!use_bf16_attn_) bk.fp8_valid_len = bk.seq_len;
    bk.pending_gdn_commit = committed;
    bk.cached_tokens.insert(bk.cached_tokens.end(), block, block + committed);

    ++st.out.spec_steps;
    st.out.spec_accepted_tokens += committed;
    st.verify_k_sum += verify_k;

    bool keep = true;
    for (std::uint32_t j = 0u; j < accepted_drafts && keep; ++j) {
      keep = emit_active_token(st, block[1u + j], nullptr);
    }
    if (keep) {
      st.next_tok = bonus_tok;
      keep = emit_active_token(st, st.next_tok, nullptr);
    }
    if (!keep || bk.seq_len + 1u >= bk.max_ctx) st.phase = ActiveGenState::Phase::Done;
    return true;
  }

  // Serial CUDA-graphed (or exact-logprob) K=1 decode step
  std::uint32_t supp = st.tc_state->step_suppress_token(st.in_thinking);
  if (supp == 0xFFFFFFFFu && min_tok_blocking) supp = tok_.im_end_id();
  float step_lse = 0.0f;
  if (!run_decode_or_verify_step(st.bank, &st.next_tok, 1u, false, supp, stream, err_out,
                                 st.params.return_logprobs,
                                 st.params.return_logprobs ? &step_lse : nullptr))
    return false;
  if (dspark_.loaded() && !st.params.disable_dspark && !st.params.return_logprobs) {
    if (!dspark_.append_context(st.bank, d_dspark_taps_, 1u, bk.seq_len, stream, err_out))
      return false;
  }
  bk.seq_len += 1u;
  bk.rope_pos += 1u;
  if (!use_bf16_attn_) bk.fp8_valid_len = bk.seq_len;
  bk.cached_tokens.push_back(st.next_tok);

  std::uint32_t forced = 0u;
  if (!st.params.raw_completion && st.in_thinking && st.params.thinking_token_budget > 0u &&
      st.think_toks >= st.params.thinking_token_budget) {
    st.next_tok = tok_.think_close_id();
    st.forced_think_close = true;
  } else if (st.tc_state->next_forced_token(forced)) {
    st.next_tok = forced;
  } else {
    st.next_tok = sample_from_topk(hp->topk, st.params, st.out.generated_ids, st.tc_state.get(),
                                   st.in_thinking, st.rng,
                                   !st.params.ignore_eos && st.forced_think_close);
    st.next_tok = st.tc_state->intercept_sampled_token(st.next_tok, st.in_thinking);
  }
  TokenLogprob step_lp;
  const TokenLogprob* step_lp_ptr = nullptr;
  if (st.params.return_logprobs) {
    step_lp = build_token_logprob(st.next_tok, step_lse, hp->topk, st.params.top_logprobs, stream);
    step_lp_ptr = &step_lp;
  }
  const bool keep = emit_active_token(st, st.next_tok, step_lp_ptr);
  if (!keep || bk.seq_len + 1u >= bk.max_ctx) st.phase = ActiveGenState::Phase::Done;
  return true;
#endif
}

bool MiniCpmoEngine::step_active_decode_batched(ActiveGenState** batch, std::uint32_t B,
                                                void* stream, std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)batch;
  (void)B;
  (void)stream;
  if (err_out) *err_out = "CUDA disabled";
  return false;
#else
  if (B == 0u) return true;
  if (B == 1u) return step_active_decode_single(*batch[0], stream, err_out);
  if (B > kMaxBanks) {
    if (err_out) *err_out = "Batched decode exceeds kMaxBanks";
    return false;
  }

  int banks[kMaxBanks]{};
  std::uint32_t toks[kMaxBanks]{};
  std::uint32_t supps[kMaxBanks]{};
  for (std::uint32_t r = 0u; r < B; ++r) {
    auto* st = batch[r];
    banks[r] = st->bank;
    toks[r] = st->next_tok;
    std::uint32_t s_id =
        st->tc_state ? st->tc_state->step_suppress_token(st->in_thinking) : 0xFFFFFFFFu;
    if (s_id == 0xFFFFFFFFu && !st->params.ignore_eos &&
        ((st->params.min_tokens > 0u && st->out.generated_ids.size() < st->params.min_tokens) ||
         st->forced_think_close)) {
      s_id = tok_.im_end_id();
    }
    supps[r] = s_id;
  }

  if (!run_batched_decode_step(banks, toks, supps, B, stream, err_out)) return false;

  auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);
  for (std::uint32_t r = 0u; r < B; ++r) {
    auto* st = batch[r];
    auto& bk = banks_[st->bank];
    bk.seq_len += 1u;
    bk.rope_pos += 1u;
    if (!use_bf16_attn_) bk.fp8_valid_len = bk.seq_len;
    bk.cached_tokens.push_back(toks[r]);

    if (st->params.should_cancel && st->params.should_cancel()) {
      st->cancelled = true;
      st->phase = ActiveGenState::Phase::Done;
      continue;
    }

    const TopKEntry* row_topk = hp->topk + static_cast<std::size_t>(r) * kTopKCap;
    std::uint32_t forced = 0u;
    if (!st->params.raw_completion && st->in_thinking && st->params.thinking_token_budget > 0u &&
        st->think_toks >= st->params.thinking_token_budget) {
      st->next_tok = tok_.think_close_id();
      st->forced_think_close = true;
    } else if (st->tc_state && st->tc_state->next_forced_token(forced)) {
      st->next_tok = forced;
    } else {
      st->next_tok = sample_from_topk(row_topk, st->params, st->out.generated_ids,
                                      st->tc_state.get(), st->in_thinking, st->rng,
                                      !st->params.ignore_eos && st->forced_think_close);
      if (st->tc_state) {
        st->next_tok = st->tc_state->intercept_sampled_token(st->next_tok, st->in_thinking);
      }
    }
    const bool keep = emit_active_token(*st, st->next_tok, nullptr);
    if (!keep || bk.seq_len + 1u >= bk.max_ctx) {
      st->phase = ActiveGenState::Phase::Done;
    }
  }
  return true;
#endif
}

void MiniCpmoEngine::finish_active_gen(ActiveGenState& st, void* stream) {
#if GLITTER_HAS_CUDA
  if (st.d_mm_feats) {
    cudaFree(st.d_mm_feats);
    st.d_mm_feats = nullptr;
  }
#endif
  if (st.bank >= 0 && st.bank < num_banks_) {
    flush_pending_gdn_commit(st.bank, stream);
  }
  st.out.decode_ms = (st.out.generated_ids.empty()) ? 0.0 : elapsed_ms(st.t_dec0);
  st.out.completion_tokens = static_cast<std::uint32_t>(st.out.generated_ids.size());
  st.out.tok_per_sec =
      (st.out.decode_ms > 0.0)
          ? (static_cast<double>(st.out.completion_tokens) * 1000.0 / st.out.decode_ms)
          : 0.0;
  if (st.out.spec_steps > 0u) {
    st.out.spec_avg_accept =
        static_cast<double>(st.out.spec_accepted_tokens) / static_cast<double>(st.out.spec_steps);
    st.out.spec_avg_verify_k =
        static_cast<double>(st.verify_k_sum) / static_cast<double>(st.out.spec_steps);
  }
  if (st.params.raw_completion) {
    st.out.thinking.clear();
    st.out.tool_calls.clear();
    st.out.content = st.out.raw_output;
    if (st.cancelled) st.out.finish_reason = "interrupted";
    else if (st.hit_stop) st.out.finish_reason = "stop";
    else st.out.finish_reason = "length";
  } else {
    parse_minicpmo_turn(st.out.raw_output, st.prep.start_in_thinking, st.out.thinking,
                        st.out.content, st.out.tool_calls,
                        st.params.tool_schema_jsons.empty() ? nullptr
                                                            : &st.params.tool_schema_jsons,
                        st.params.request_id);
    if (st.cancelled) {
      st.out.finish_reason = "interrupted";
    } else if (!st.out.tool_calls.empty()) {
      st.out.finish_reason = "tool_calls";
    } else if (st.hit_stop) {
      st.out.finish_reason = "stop";
    } else {
      st.out.finish_reason = "length";
    }
  }
  st.phase = ActiveGenState::Phase::Done;
}

bool MiniCpmoEngine::forward_logits(const std::vector<std::uint32_t>& ids, int bank,
                                    std::vector<float>& logits_out, void* stream,
                                    std::string* err_out) {
  if (!loaded_ || ids.empty()) {
    if (err_out) *err_out = "MiniCpmoEngine::forward_logits invalid state";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)bank;
  (void)logits_out;
  (void)stream;
  if (err_out) *err_out = "CUDA disabled";
  return false;
#else
  const int b = std::clamp(bank, 0, num_banks_ - 1);
  reset_cache(stream, b);
  if (!prefill_range(b, ids, 0u, static_cast<std::uint32_t>(ids.size()), cfg_.prefill_chunk, true,
                     false, nullptr, nullptr, nullptr, stream, nullptr, nullptr, err_out))
    return false;

  std::vector<std::uint16_t> h_bf16(cfg_.vocab_size);
  auto s = static_cast<cudaStream_t>(stream);
  cudaMemcpyAsync(h_bf16.data(), d_logits_, cfg_.vocab_size * 2u, cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);

  logits_out.resize(cfg_.vocab_size);
  for (std::uint32_t i = 0u; i < cfg_.vocab_size; ++i) {
    const std::uint32_t u = static_cast<std::uint32_t>(h_bf16[i]) << 16;
    std::memcpy(&logits_out[i], &u, 4);
  }
  return true;
#endif
}

void MiniCpmoEngine::duplex_reset(void* stream) {
  reset_cache(stream, 0);
  duplex_.reset();
}

bool MiniCpmoEngine::duplex_prepare(std::string_view system_prompt,
                                    std::uint32_t force_listen_count, void* stream,
                                    std::string* err_out) {
  if (!loaded_) {
    if (err_out) *err_out = "MiniCpmoEngine not loaded";
    return false;
  }
  duplex_reset(stream);
  duplex_.set_force_listen_count(force_listen_count);
  if (system_prompt.empty()) return true;
#if !GLITTER_HAS_CUDA
  (void)stream;
  if (err_out) *err_out = "MiniCpmoEngine::duplex_prepare requires CUDA";
  return false;
#else
  std::string hdr = "<|im_start|>system\n";
  hdr.append(system_prompt);
  hdr += "<|im_end|>\n";
  auto ids = tok_.encode(hdr, true);
  if (ids.empty()) return true;
  CanvasPos3D pos3d;
  duplex_.canvas().emit_text(static_cast<std::uint32_t>(ids.size()), pos3d);
  return prefill_range(0, ids, 0u, static_cast<std::uint32_t>(ids.size()), cfg_.prefill_chunk,
                       false, false, &pos3d, nullptr, nullptr, stream, nullptr, nullptr, err_out);
#endif
}

bool MiniCpmoEngine::duplex_step(const float* audio_pcm_16k, std::size_t audio_samples,
                                 const std::uint8_t* frame_rgb, std::uint32_t frame_w,
                                 std::uint32_t frame_h, std::uint32_t max_speak_tokens,
                                 float speak_threshold, bool generate_tts_codes,
                                 DuplexUnitResult& res_out, void* stream, std::string* err_out,
                                 float listen_prob_scale) {
  res_out = DuplexUnitResult{};
  res_out.unit_index = duplex_.unit_index();
  if (!loaded_) {
    if (err_out) *err_out = "MiniCpmoEngine not loaded";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)audio_pcm_16k;
  (void)audio_samples;
  (void)frame_rgb;
  (void)frame_w;
  (void)frame_h;
  (void)max_speak_tokens;
  (void)speak_threshold;
  (void)generate_tts_codes;
  (void)listen_prob_scale;
  (void)stream;
  if (err_out) *err_out = "MiniCpmoEngine::duplex_step requires CUDA";
  return false;
#else
  auto s = static_cast<cudaStream_t>(stream);
  std::vector<std::uint32_t> unit_ids;
  std::vector<std::int32_t> mm_map;
  CanvasPos3D pos3d;

  auto push_tok = [&](std::uint32_t id) {
    if (id == 0xFFFFFFFFu) return;
    unit_ids.push_back(id);
    mm_map.push_back(-1);
    duplex_.canvas().emit_text(1u, pos3d);
  };

  // Official barge-in `close_broken_unit()`: close any interrupted AI spoken slot & unit first,
  // reset any leftover TTS acoustic KV cache from the interrupted turn, and always clear the
  // consumed barge-in flag so the next user turn can receive a spoken reply!
  if (duplex_.has_broken_unit() || duplex_.is_interrupted()) {
    tts_.reset();
  }
  if (duplex_.has_broken_unit()) {
    push_tok(tok_.ai_spoken_slot_close_id());
    push_tok(tok_.unit_end_id());
    duplex_.mark_broken_unit_closed();
  }
  duplex_.clear_barge_in();

  // Encode optional video frame AND optional streaming audio SIMULTANEOUSLY in the same unit!
  const void* d_vis = nullptr;
  std::uint32_t n_vis = 0u, gh = 0u, gw = 0u;
  if (frame_rgb != nullptr && frame_w > 0u && frame_h > 0u && vision_.loaded()) {
    const auto tv0 = std::chrono::steady_clock::now();
    if (!vision_.encode_rgb(frame_rgb, frame_w, frame_h, d_vis, n_vis, gh, gw, stream, err_out))
      return false;
    res_out.vision_ms = elapsed_ms(tv0);
  }
  const void* d_aud = nullptr;
  std::uint32_t n_aud = 0u;
  if (audio_pcm_16k != nullptr && audio_samples > 0u && audio_.loaded()) {
    const auto ta0 = std::chrono::steady_clock::now();
    if (!audio_.encode_pcm_16k(audio_pcm_16k, audio_samples, true, d_aud, n_aud, stream, err_out))
      return false;
    res_out.audio_ms = elapsed_ms(ta0);
  }

  void* d_both_mm = nullptr;
  struct BothGuard {
    void*& p;
    ~BothGuard() {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    }
  } both_guard{d_both_mm};

  const void* mm_feats = nullptr;
  std::uint32_t aud_feat_off = 0u;
  if (n_vis > 0u && n_aud > 0u) {
    const std::size_t vb = static_cast<std::size_t>(n_vis) * cfg_.hidden_size * 2u;
    const std::size_t ab = static_cast<std::size_t>(n_aud) * cfg_.hidden_size * 2u;
    if (cudaMalloc(&d_both_mm, vb + ab) != cudaSuccess) {
      if (err_out) *err_out = "MiniCpmoEngine::duplex_step cudaMalloc mm concat failed";
      return false;
    }
    cudaMemcpyAsync(d_both_mm, d_vis, vb, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(static_cast<std::uint8_t*>(d_both_mm) + vb, d_aud, ab,
                    cudaMemcpyDeviceToDevice, s);
    mm_feats = d_both_mm;
    aud_feat_off = n_vis;
  } else if (n_vis > 0u) {
    mm_feats = d_vis;
  } else if (n_aud > 0u) {
    mm_feats = d_aud;
  }

  // Official `cap_duplex.py` slot-protocol unit sequence:
  //   <unit>
  //   [<user_video_slot> <image> <unk>*n_vis </image> </user_video_slot>]
  //   [<user_audio_slot> <|audio|>*n_aud </user_audio_slot>]
  //   <ai_spoken_slot>  <-- listen/speak logits read right here!
  const auto tp0 = std::chrono::steady_clock::now();
  push_tok(tok_.unit_start_id());

  if (n_vis > 0u) {
    push_tok(tok_.user_video_slot_open_id());
    CanvasImageSpec spec;
    spec.thumb_tokens = n_vis;
    spec.thumb_h = gh;
    spec.thumb_w = gw;
    duplex_.canvas().emit_image(spec, pos3d);
    if (tok_.image_start_id() != 0xFFFFFFFFu) {
      unit_ids.push_back(tok_.image_start_id());
      mm_map.push_back(-1);
    }
    for (std::uint32_t i = 0u; i < n_vis; ++i) {
      unit_ids.push_back(tok_.unk_id());
      mm_map.push_back(static_cast<std::int32_t>(i));
    }
    if (tok_.image_end_id() != 0xFFFFFFFFu) {
      unit_ids.push_back(tok_.image_end_id());
      mm_map.push_back(-1);
    }
    push_tok(tok_.user_video_slot_close_id());
  }
  if (n_aud > 0u) {
    push_tok(tok_.user_audio_slot_open_id());
    const std::uint32_t a_id = (tok_.audio_placeholder_id() != 0xFFFFFFFFu)
                                   ? tok_.audio_placeholder_id()
                                   : tok_.unk_id();
    for (std::uint32_t i = 0u; i < n_aud; ++i) {
      unit_ids.push_back(a_id);
      mm_map.push_back(static_cast<std::int32_t>(aud_feat_off + i));
      duplex_.canvas().emit_text(1u, pos3d);
    }
    push_tok(tok_.user_audio_slot_close_id());
  }
  push_tok(tok_.ai_spoken_slot_open_id());

  if (unit_ids.empty()) {
    duplex_.on_unit_complete(false, false);
    return true;
  }

  if (!prefill_range(0, unit_ids, 0u, static_cast<std::uint32_t>(unit_ids.size()),
                     cfg_.prefill_chunk, true, false, &pos3d, mm_feats, &mm_map, stream, nullptr,
                     nullptr, err_out))
    return false;
  res_out.prefill_ms = elapsed_ms(tp0);

  // Read listen/speak logits directly from `<ai_spoken_slot>` output logits in `d_logits_`
  float l_listen = 0.0f, l_speak = 0.0f;
  if (tok_.listen_id() < cfg_.vocab_size && tok_.speak_id() < cfg_.vocab_size) {
    std::uint16_t raw_l = 0, raw_s = 0;
    cudaMemcpyAsync(&raw_l,
                    static_cast<const std::uint8_t*>(d_logits_) +
                        static_cast<std::size_t>(tok_.listen_id()) * 2u,
                    2u, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(&raw_s,
                    static_cast<const std::uint8_t*>(d_logits_) +
                        static_cast<std::size_t>(tok_.speak_id()) * 2u,
                    2u, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    std::uint32_t ul = static_cast<std::uint32_t>(raw_l) << 16;
    std::uint32_t us = static_cast<std::uint32_t>(raw_s) << 16;
    std::memcpy(&l_listen, &ul, 4);
    std::memcpy(&l_speak, &us, 4);
  }

  const bool speak =
      duplex_.decide_speak(l_listen, l_speak, speak_threshold, res_out.p_speak, listen_prob_scale);
  res_out.is_listen = !speak;

  const auto td0 = std::chrono::steady_clock::now();
  auto* hp = static_cast<HostPinnedStepIo*>(h_pinned_io_);
  auto emit_k1 = [&](std::uint32_t tid) -> bool {
    if (tid == 0xFFFFFFFFu) return true;
    if (!run_decode_or_verify_step(0, &tid, 1u, false, 0xFFFFFFFFu, stream, err_out)) return false;
    banks_[0].seq_len += 1u;
    banks_[0].rope_pos += 1u;
    if (!use_bf16_attn_) banks_[0].fp8_valid_len = banks_[0].seq_len;
    banks_[0].cached_tokens.push_back(tid);
    CanvasPos3D dummy_p;
    duplex_.canvas().emit_text(1u, dummy_p);
    return true;
  };

  if (!speak) {
    if (!emit_k1(tok_.listen_id())) return false;
    if (!emit_k1(tok_.ai_spoken_slot_close_id())) return false;
    if (!emit_k1(tok_.unit_end_id())) return false;
    res_out.decode_ms = elapsed_ms(td0);
    duplex_.on_unit_complete(false, false);
    return true;
  }

  // Speaking mode: feed `<|speak|>`, then for each spoken token feed `tok_id` FIRST and capture
  // `d_hidden_` of `tok_id` itself (exact `cap_duplex.py:842-855` semantic hidden alignment!).
  const std::uint32_t speak_start_tok =
      (tok_.speak_id() != 0xFFFFFFFFu) ? tok_.speak_id() : hp->topk[0].idx;
  bool ended_turn = false;
  bool barged_in = false;
  std::uint32_t cap_count = 0u;

  if (!emit_k1(speak_start_tok)) return false;

  for (std::uint32_t step = 0u; step < max_speak_tokens; ++step) {
    if (duplex_.is_interrupted()) {
      barged_in = true;
      break;
    }
    const std::uint32_t next_tok = hp->topk[0].idx;
    if (next_tok == tok_.chunk_eos_id() || next_tok == tok_.chunk_tts_eos_id() ||
        next_tok == tok_.ai_spoken_slot_close_id() || next_tok == tok_.unit_end_id()) {
      break;
    }
    // Feed `next_tok` into the LLM first so `d_hidden_` corresponds to `next_tok` itself
    if (!emit_k1(next_tok)) return false;
    if (next_tok == tok_.turn_eos_id() || next_tok == tok_.im_end_id() ||
        next_tok == tok_.tts_eos_id()) {
      ended_turn = true;
      break;
    }
    if (cap_count < 512u) {
      cudaMemcpyAsync(static_cast<std::uint8_t*>(d_tts_hidden_cap_) +
                          static_cast<std::size_t>(cap_count) * cfg_.hidden_size * 2u,
                      d_hidden_, cfg_.hidden_size * 2u, cudaMemcpyDeviceToDevice, s);
      ++cap_count;
    }
    res_out.text_tokens.push_back(next_tok);
    res_out.text += tok_.decode_token(next_tok, false);
  }

  if (barged_in) {
    duplex_.mark_broken_unit_open();
    tts_.reset();
  } else {
    if (!emit_k1(tok_.ai_spoken_slot_close_id())) return false;
    if (!emit_k1(tok_.unit_end_id())) return false;
  }
  res_out.end_of_turn = ended_turn;
  res_out.decode_ms = elapsed_ms(td0);

  if (!barged_in && generate_tts_codes && tts_.loaded() &&
      (!res_out.text_tokens.empty() || (ended_turn && tts_.kv_len() > 0u))) {
    const auto tt0 = std::chrono::steady_clock::now();
    const void* hidden_cond =
        (!res_out.text_tokens.empty() && cap_count == res_out.text_tokens.size())
            ? d_tts_hidden_cap_
            : nullptr;
    const std::uint32_t max_aud = ended_turn ? 150u : 26u;
    const std::uint32_t min_aud = (ended_turn || tts_.kv_len() == 0u) ? 0u : 26u;
    if (!tts_.generate_codes(res_out.text_tokens, hidden_cond, max_aud, 0.8f, res_out.audio_codes,
                             stream, err_out, nullptr, 0u, ended_turn, min_aud, 20u, 0.7f, 1.05f))
      return false;
    res_out.tts_ms = elapsed_ms(tt0);
  }
  duplex_.on_unit_complete(!barged_in, ended_turn || barged_in);
  return true;
#endif
}

}  // namespace glitter::minicpmo
