<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/hero-benchmarks.png" alt="SparkOmni on one NVIDIA DGX Spark (GB10 / SM121): flat 13.0K–13.5K tok/s prefill and flat 110–122 tok/s decode through 262,144 tokens, 146 tok/s DSpark-15, and 23x RT 24 kHz full-duplex voice." width="100%"></p>

# SparkOmni

**Full-duplex omni-to-omni AI on one NVIDIA DGX Spark (GB10 / SM121), powered by [Glitter](https://github.com/Enntity/glitter).**

SparkOmni sees through your camera, listens through your microphone, reasons across **262,144 (`256K`) tokens with zero cliff on both prefill (`13,019–13,544 tok/s`) and decode (`110–122 tok/s`, `3.51×` faster @ 262K)**, and talks back with real 24 kHz voice and instant `<1 ms` lock-free barge-in — all from a single native C++20/CUDA SM121 server (`glitter serve-sparkomni`) launching with **MiniCPM-o 5.5** (`35B-A3B` MoE, Apache-2.0).

<p align="center">
  <img src="docs/assets/demo-duplex.gif" alt="Live full-duplex omni-to-omni video+audio streaming on one DGX Spark with real-time P(speak), 24 kHz Token2Wav voice synthesis (23x RT), and lock-free barge-in." width="88%">
</p>

## Verified Results on One NVIDIA DGX Spark (GB10 / SM121)

Zero TensorRT. Zero CUTLASS. Zero Python in the inference hot path. Every number below was measured live on one NVIDIA DGX Spark (`GB10`, 48 SMs, 128 GB UMA) — see [results/README.md](results/README.md) for full receipts.

| Context Length | Prefill Throughput | Serial `K=1` Decode *(Default Sparse-4K FP8)* | Exact Dense FP8 Decode *(`DENSE_DECODE=1`)* | BF16 Baseline |
|---:|---:|---:|---:|---:|
| 1,024 *(cold)* | 8,325 tok/s *(123 ms)* | **122.4 tok/s** *(8.17 ms/tok)* | 122.1 tok/s | 114.5 tok/s |
| 4,096 | **12,255 tok/s** *(334 ms)* | **117.1 tok/s** *(8.54 ms/tok)* | 119.5 tok/s | 109.2 tok/s |
| 16,384 | **13,544 tok/s** *(1.21 s)* | **116.0 tok/s** *(8.62 ms/tok)* | 110.7 tok/s | 95.8 tok/s |
| 65,536 | **13,418 tok/s** *(4.88 s)* | **113.9 tok/s** *(8.78 ms/tok)* | 88.5 tok/s | 67.2 tok/s |
| 131,072 | **13,255 tok/s** *(9.89 s)* | **112.6 tok/s** *(8.88 ms/tok)* | 70.4 tok/s | 48.0 tok/s |
| **262,080 (`256K`)** | **13,019 tok/s** *(20.1 s)* | **109.4–110.7 tok/s** (**3.51×**) | **50.1–52.4 tok/s** (**1.66×**) | 31.5 tok/s |

- **6 / 6 Needle-in-a-Haystack PASS (`16K` → `245,049` tokens):** Exact passcode retrieval at `10%–50%` depth with **both** bounding-box block-sparse prefill AND bounding-box block-sparse decode active (`13,022–13,251 tok/s` prefill).
- **DSpark-15 Speculative Decode (`Hot-49K` FP8 + L2 FP8 Markov + Dual-SAM Copy Drafter):** **138–141 tok/s** Prose, **142–147 tok/s** Python/Fib, **130–134 tok/s** C++20, **120–129 tok/s** JSON.
- **Full-Duplex 1 Hz TDM Pipeline (`~190–265 ms` per 1,000 ms tick):**
  - `Whisper-Medium 24L` audio encoder: **`6.84 ms`** / 1.0 s PCM
  - `MiniCPMV4_7 27L` HD vision + resampler + 3D Canvas M-RoPE: **`46.04 ms`** / 448×448 frame
  - `MiniCPMTTS 20L` CUDA-graphed 25 Hz acoustic LM: **`47.83 ms`** / 1.0 s speech
  - `Token2Wav` 24 kHz causal vocoder: **`173.1 ms`** / 4.0 s speech (**`23.1×` real time**)

<p align="center">
  <img src="docs/assets/demo-vision.gif" alt="Live Omnimodal Blitz: HD dynamic-slice vision reading distant highway signs, native Whisper-24L English speech transcription, and 155+ tok/s DSpark-15 code generation." width="48%">
  &nbsp;
  <img src="docs/assets/demo-256k.gif" alt="Live 65K Needle-in-a-Haystack extraction at 13,300+ tok/s prefill and 119 tok/s decode alongside the verified flat 4K-to-262,144 context curve." width="48%">
</p>

## Quickstart (DGX Spark / GB10)

```bash
# 1. Start native Glitter SM121 server (:8018) + Live Studio UI (:8080)
./start.sh

# 2. Or include the live 24 kHz Token2Wav voice vocoder (:8019)
docker build -f install/Dockerfile.token2wav -t sparkomni-token2wav:latest .
TOKEN2WAV_DOCKER=1 ./start.sh

# 3. Verify health, SSE streaming, duplex & barge-in
./start.sh smoke

# 4. Interactive terminal client (chat, HD vision, audio, or full-duplex MP4)
./start.sh cli
./start.sh cli --image photo.png "Read the street signs in this photo."
./start.sh cli --duplex-video clip.mp4 --save-wav reply.wav
```

Open **`http://127.0.0.1:8080`** for the **SparkOmni Live Studio** — featuring:
- **Live Duplex Mode:** Simultaneous camera + 16 kHz mic (or local MP4/audio drop), animated acoustic orb, live `P(speak)` gauge, 24 kHz Token2Wav voice playback, live zero-shot voice cloning, and instant lock-free **Barge-In**.
- **Omni Chat · 256K Workbench:** Drag-and-drop HD images, WAV audio, or massive codebases, real-time KV context gauge, DSpark-15 & Thinking toggles, and one-click live **16K / 64K / 131K / 245K NIAH** benchmarks.

## API Surface

| Endpoint | Description |
|---|---|
| `GET /health` | Engine readiness, KV/scratch telemetry, active modules & Token2Wav status |
| `GET /v1/models` | OpenAI-compatible model listing (`sparkomni`) |
| `POST /v1/chat/completions` | OpenAI-compatible chat + SSE streaming (`image_url`, `input_audio`, `enable_thinking`, `dspark`) |
| `POST /v1/duplex/prepare` | Initialize full-duplex TDM session with system prompt |
| `POST /v1/duplex/step` | Simultaneous 1.0 s video frame + 16 kHz audio tick -> `p_speak`, spoken text, 25 Hz codes, 24 kHz WAV |
| `POST /v1/duplex/barge_in` | Lock-free `<1 ms` atomic interrupt (`close_broken_unit()`) |
| `POST /v1/duplex/voice` | Live zero-shot Token2Wav voice cloning from a reference WAV |
| `POST /v1/audio/speak` | Direct 24 kHz WAV synthesis from text or acoustic codes |
| `POST /v1/reset` | Clear KV cache & GDN recurrent state |

## Runtime Precision Toggles

| Environment Variable | Effect |
|---|---|
| *(default)* | Bounding-box block-sparse FP8 prefill (`13K+ tok/s`) + block-sparse FP8 decode (`110–122 tok/s` flat to 262K, 6/6 NIAH PASS) |
| `GLITTER_MINICPMO_DENSE_DECODE=1` | Exact full-context FP8 KV decode (`50–122 tok/s` across 262K) |
| `GLITTER_MINICPMO_DENSE_PREFILL=1` | Exact full-context FP8 KV prefill |
| `GLITTER_MINICPMO_BF16_ATTN=1` | Pure BF16 KV attention parity mode |

## Repository Layout

- `start.sh` — One-command launcher for `glitter serve-sparkomni`, optional 24 kHz `Token2Wav` container, and Studio Gateway.
- `web/index.html` — Single-file SparkOmni Live Studio UI (zero build step, cloned from SparkLive's glassmorphic design).
- `gateway/omni_gateway.py` — Zero-dependency HTTP/SSE duplex proxy + Token2Wav audio bridge.
- `gateway/token2wav_service.py` & `install/Dockerfile.token2wav` — 24 kHz causal Token2Wav vocoder service (`23× RT`).
- `clients/sparkomni_cli.py` — Terminal REPL, vision/audio/duplex MP4 runner, and WAV synthesizer.
- `install/smoke.py` — End-to-end API, SSE, duplex, barge-in, and reset verification suite.
- `install/glitter-source.json` — Pinned Glitter C++20/CUDA SM121 engine revision.
- `demo/` — Automated live 1080p Playwright/Chrome + ffmpeg demo recorder & title cards.
- `results/` — Verifiable GB10 benchmark and 6/6 NIAH receipts.
