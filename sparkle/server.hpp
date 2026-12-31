// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace glitter::minicpmo {

struct OmniServerConfig {
  std::string pack_path;
  std::string host{"127.0.0.1"};
  std::uint16_t port{8018};
  std::string model_id{"sparkomni"};
  std::string web_dir;
  std::string api_key;
  std::uint32_t max_ctx{0};          // 0 = use sparkle.json option (default 262144)
  std::uint32_t prefill_chunk{0};    // 0 = use sparkle.json option (default 16384)
  std::uint32_t bg_max_ctx{0};       // 0 = use sparkle.json option / slot_max_ctx
  std::uint32_t aux_max_ctx{0};      // 0 = use sparkle.json option / slot_max_ctx
  std::uint32_t slot_max_ctx{0};     // 0 = use sparkle.json option (default 32768)
  std::uint32_t max_concurrent{8};   // Concurrent KV slots / continuous batch size (1..16)
  std::uint32_t max_queue{64};       // Max queued waiting requests before HTTP 429
  std::uint32_t max_connections{128}; // Max concurrent HTTP sockets before HTTP 503
  std::size_t max_body_bytes{67108864};  // 64 MiB (256K prompts + HD images + audio)
  bool quiet{false};
};

/// Run the standalone native HTTP/1.1 + SSE SparkOmni continuous-batching server until SIGINT/SIGTERM.
int run_omni_http_server(const OmniServerConfig& cfg);

/// Parse CLI arguments and run `glitter serve-sparkomni` / `sparkomni-server`.
int omni_serve_cli_main(int argc, char** argv);

}  // namespace glitter::minicpmo
