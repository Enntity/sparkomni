<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkOmni

**Full-duplex omni-to-omni AI on one NVIDIA DGX Spark (GB10 / SM121), powered by [Glitter](https://github.com/Enntity/glitter).**

SparkOmni sees through your camera, listens through your microphone, reasons across **262,144 (`256K`) tokens at 12.9K–13.6K tok/s flat prefill**, and talks back with instant barge-in — all from a single unified C++20/CUDA SM121 engine (`glitter serve-sparkomni`) launching with **MiniCPM-o 5.5** (`35B-A3B` MoE, Apache-2.0).

## Highlights (1× NVIDIA DGX Spark / GB10)

- **Flat 12.2K–13.6K tok/s Prefill from 4K to 262K (`256K` in 20.3 s):** Persistent incremental FP8 KV shadow + exact 64-token bounding-box Top-K sparse FP8 FlashAttention-2 with fused NVFP4 epilogue (`4.79×` faster at 256K, **6/6 Needle-in-a-Haystack** up to 245K).
- **Fast Native Decode + DSpark-15 Speculative Decoding:** `114.5 tok/s` serial K=1 CUDA-graphed decode, `147 tok/s` DSpark-15 + Dual-SAM Copy drafter (further decode roofline optimizations in progress).
- **Real-Time Full-Duplex Omnimodal Pipeline (`<220 ms` per 1.0 s TDM tick):**
  - Whisper-Medium 24L audio encoder: **`7.23 ms`** / 1.0 s PCM
  - MiniCPMV4_7 27L vision + window merger + resampler + HD slicing + 3D Canvas M-RoPE: **`46.91 ms`** / 448×448 frame
  - CUDA-graphed 20L Llama-768 MiniCPMTTS acoustic LM: **`48.13 ms`** / 25 codes (1.0 s speech)
  - Simultaneous live video + audio + spoken response + instant barge-in via official `<unit>` TDM slot protocol.
- **SparkLive-Derived Live Studio Client (`web/index.html`) + CLI (`clients/sparkomni_cli.py`):** Open in any browser for live camera + mic full-duplex conversation, live `P(speak)` gauge, drag-and-drop 256K document/image/audio reasoning, and real-time GB10 telemetry HUD.

## Repository Layout

- `start.sh` — One-command launcher for `glitter serve-sparkomni` + gateway + live studio client.
- `web/index.html` — Single-file SparkOmni Live Studio client (cloned from SparkLive's glassmorphic design).
- `gateway/omni_gateway.py` — Browser WebSocket/HTTP duplex bridge + Token2Wav streaming audio vocoder.
- `clients/sparkomni_cli.py` — Fast terminal & multimodal scripting client.
- `demo/` — Automated demo drivers and crisp 60fps video recorders.
- `install/glitter-source.json` — Pinned Glitter C++20/CUDA SM121 engine commit.
- `results/` — Verifiable GB10 benchmark and NIAH receipts.
