<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.png" alt="SparkOmni: MiniCPM-o 5.5 35B full-duplex omni-to-omni AI on one NVIDIA DGX Spark with Glitter — Exact Dense FP8 262K context by default, 12.9K tok/s prefill, 123 tok/s K=1 decode, 159 tok/s DSpark-15, 388 tok/s batched concurrency, and 23x RT 24 kHz voice." width="100%"></p>

# SparkOmni

**Run full-duplex vision, speech, 24 kHz voice, and continuous-batched 256K inference locally on one NVIDIA DGX Spark.**
Send live video frames, microphone audio, HD images, or 256K-token prompts to one native
C++20/CUDA SM121 server (`sparkomni-server`) powered by [Glitter](https://github.com/Enntity/glitter)
and **MiniCPM-o 5.5** (`35B-A3B` MoE, NVFP4, Apache-2.0), and connect immediately with
the built-in **Live Studio** web demo client or CLI.

- **Exact Dense FP8 full-context attention across 262,144 (`256K`) tokens by default.**
  `12,298–12,881 tok/s` prefill at `4K–16K` (`10,285 tok/s` at `32K`, `7,492 tok/s` at `64K`,
  `2,786 tok/s` at `256K`) and `123.1 → 50.4–51.6 tok/s` serial `K=1` decode (`1.64×` faster
  than BF16 at 262K) with full dense attention coverage. An opt-in **experimental** Sparse-4K
  acceleration mode (`GLITTER_MINICPMO_EXPERIMENTAL_SPARSE=1`) is also available for
  throughput-first workloads (see caveats below).
- **True continuous-batched concurrency (`299–388 tok/s` aggregate).** Coalesced multi-slot
  `M=B` NVFP4/MoE/GDN decode across up to **8 default (`491K` KV tokens in `~39 GiB`)** or
  **16 configurable (`753K` KV tokens in `~47.5 GiB`)** concurrent KV banks, with automatic
  prefix-cache bank routing, Shortest-Remaining-Prefill-First chunk interleaving, Bank-0
  full-duplex pin protection, bounded queues (`429`/`503`), and session-isolated 24 kHz Token2Wav.
- **Full-duplex 1 Hz TDM omni-to-omni.** Simultaneous camera + 16 kHz mic input, live
  `P(speak)` turn taking, `<1 ms` lock-free barge-in, native `Whisper-Medium 24L` audio
  (`6.84 ms`), `MiniCPMV4_7` HD vision (`46.04 ms`), CUDA-graphed `MiniCPMTTS` (`47.83 ms`),
  and streaming 24 kHz `Token2Wav` voice synthesis (`23.1×` real time).
- **True one-command launch with built-in demo client.** `./start.sh` builds `sparkomni-server`
  out-of-tree against public [Enntity/glitter](https://github.com/Enntity/glitter), downloads
  and SHA-256 verifies [Enntity/MiniCPM-o-5_5-NVFP4-Sparkle](https://huggingface.co/Enntity/MiniCPM-o-5_5-NVFP4-Sparkle),
  and opens **SparkOmni Live Studio** at `http://127.0.0.1:8080`.

<p align="center">
  <img src="docs/assets/demo-duplex.gif" alt="Live 1x real-time full-duplex video and 24 kHz English voice conversation on one DGX Spark with <1 ms barge-in." width="88%">
</p>

## Results on one DGX Spark (GB10 / SM121)

Zero TensorRT. Zero CUTLASS. Zero Python in the inference hot path. Every number below
was measured live on one idle NVIDIA DGX Spark (`GB10`, 48 SMs, 128 GB UMA) — see
[results/README.md](results/README.md) for raw command receipts.

### 1. 262,144 (`256K`) Context Scaling — Exact Dense FP8 (Default) vs Experimental Sparse-4K

By default, SparkOmni runs **exact Dense FP8 attention** across the entire context window
for both prefill and decode to preserve long-context retrieval, multi-hop reasoning, and
perplexity fidelity.

| Context Length | Default Dense FP8 Prefill | Default Dense FP8 Decode (`K=1`) | Experimental Sparse-4K Prefill* | Experimental Sparse-4K Decode* | BF16 Baseline Decode |
|---:|---:|---:|---:|---:|---:|
| 1,024 *(cold)* | 7,814 tok/s *(131 ms)* | **123.1 tok/s** *(8.12 ms/tok)* | 8,325 tok/s *(123 ms)* | 122.4 tok/s | 114.5 tok/s |
| 4,096 | **12,468 tok/s** *(329 ms)* | **120.7 tok/s** *(8.28 ms/tok)* | 12,255 tok/s *(334 ms)* | 117.1 tok/s | 109.2 tok/s |
| 8,192 | **12,881 tok/s** *(636 ms)* | **117.8 tok/s** *(8.49 ms/tok)* | 13,121 tok/s *(624 ms)* | 116.7 tok/s | 103.4 tok/s |
| 16,384 | **12,298 tok/s** *(1.33 s)* | **110.8 tok/s** *(9.03 ms/tok)* | 13,544 tok/s *(1.21 s)* | 116.0 tok/s | 95.8 tok/s |
| 32,768 | **10,285 tok/s** *(3.19 s)* | **103.0 tok/s** *(9.71 ms/tok)* | 13,478 tok/s *(2.43 s)* | 113.9 tok/s | 84.8 tok/s |
| 65,536 | **7,492 tok/s** *(8.75 s)* | **89.0 tok/s** *(11.24 ms/tok)* | 13,418 tok/s *(4.88 s)* | 113.9 tok/s | 67.2 tok/s |
| 131,072 | **4,798 tok/s** *(27.3 s)* | **71.7 tok/s** *(13.94 ms/tok)* | 13,255 tok/s *(9.89 s)* | 112.6 tok/s | 48.0 tok/s |
| **262,080 (`256K`)** | **2,786 tok/s** *(94.1 s)* | **50.4–51.6 tok/s** (**1.64×**) | 13,019 tok/s *(20.1 s)* | 109.4–110.7 tok/s | 31.5 tok/s |

> **\*Experimental Sparse-4K Acceleration (`GLITTER_MINICPMO_EXPERIMENTAL_SPARSE=1`, off by default):**
> The current 64-token bounding-box Sparse-4K mode caps distant attention to 4,096 tokens per query group.
> While it achieves flat `13.0–13.5K tok/s` prefill and `110–122 tok/s` decode (and passes single-needle
> NIAH), paired long-context quality evaluations (`8K–256K`) show material accuracy degradation on
> multi-key retrieval, multi-hop reasoning, cross-file formulas, and continuation perplexity compared to
> exact Dense FP8. Keep the default **Dense FP8** mode for accuracy-sensitive workloads while we replace
> Sparse-4K with a fidelity-preserving long-context acceleration kernel.

### 2. Continuous-Batched Concurrency (`sparkomni-server`, End-to-End HTTP)

Single requests (`B=1`) automatically use CUDA-graphed **DSpark-15** speculative decoding
(`138–159 tok/s`). When `B >= 2` requests overlap, the native scheduler switches into true
coalesced `M=B` NVFP4/MoE/GDN batched decode across independent KV banks (`932/948` char
prefix parity vs `B=1`):

| Concurrent Requests (`B`) | Aggregate Throughput | Per-User Speed | Scaling vs `B=1` | Resident Memory (`128 GB` UMA) |
|---:|---:|---:|---:|---:|
| **1** *(DSpark-15)* | **138–159 tok/s** | 138–159 tok/s | — | `~39 GiB` *(8 banks: `262K + 7×32K`)* |
| **1** *(serial)* | **115.7 tok/s** | 115.7 tok/s | `1.00×` | `~39 GiB` *(8 banks: `491K` total KV)* |
| **2** | **164.6 tok/s** | 82.3 tok/s | `1.42×` | `~39 GiB` |
| **4** | **223.2 tok/s** | 55.8 tok/s | `1.93×` | `~39 GiB` |
| **8** *(default max)* | **299.2 tok/s** | 37.4 tok/s | **`2.59×`** | `~39 GiB` *(leaves `~89 GiB` free)* |
| **16** *(`--max-concurrent 16`)* | **388.0 tok/s** | 24.3 tok/s | **`3.35×`** | `~47.5 GiB` *(16 banks: `753K` total KV)* |

- **DSpark-15 Speculative Decode (`Hot-49K` FP8 + L2 FP8 Markov + Dual-SAM Copy):**
  **138–141 tok/s** Prose, **142–159 tok/s** Python/Code, **130–134 tok/s** C++20, **120–129 tok/s** JSON.
- **Full-Duplex 1 Hz TDM Pipeline:** `Whisper-Medium 24L` **`6.84 ms`** / 1 s PCM ·
  `MiniCPMV4_7 27L` **`46.04 ms`** / 448×448 frame · `MiniCPMTTS 20L` **`47.83 ms`** / 1 s speech ·
  streaming `Token2Wav` 24 kHz vocoder **`173.1 ms`** / 4 s speech (**`23.1×` RT**).

<p align="center">
  <img src="docs/assets/demo-vision.gif" alt="Live Omnimodal Blitz: HD dynamic-slice vision reading distant highway signs, native Whisper-24L English speech transcription, and 159 tok/s DSpark-15 code generation." width="48%">
  &nbsp;
  <img src="docs/assets/demo-256k.gif" alt="Live 65K Needle-in-a-Haystack extraction on one NVIDIA DGX Spark." width="48%">
</p>

## Quickstart

On one NVIDIA DGX Spark (`GB10`, SM121):

```bash
git clone https://github.com/Enntity/sparkomni.git
cd sparkomni

# Automatically builds sparkomni-server against public Enntity/glitter (~25 s),
# downloads + SHA-256 verifies Enntity/MiniCPM-o-5_5-NVFP4-Sparkle (~23 GiB),
# and launches the native concurrent server (:8018) + Live Studio demo client (:8080).
./start.sh
```

Then open **`http://127.0.0.1:8080`** in Chrome or Safari.

- **Enable live 24 kHz English voice output (auto-builds Token2Wav container & uses built-in `ref_audio_en.wav`):**
  ```bash
  TOKEN2WAV_DOCKER=1 ./start.sh
  ```
- **Scale up to 16 concurrent KV slots (`388 tok/s` aggregate):**
  ```bash
  MAX_CONCURRENT=16 ./start.sh
  ```
- **Opt in to experimental Sparse-4K long-context acceleration (trades accuracy for flat 256K speed):**
  ```bash
  GLITTER_MINICPMO_EXPERIMENTAL_SPARSE=1 ./start.sh
  ```
- **Build Docker image instead of native binary:**
  ```bash
  ./start.sh build --docker
  ```
- **Connect only the demo client to an existing server:**
  ```bash
  BACKEND_URL=http://127.0.0.1:8018 ./start.sh client
  ```
- **Run the end-to-end verification suite (API, SSE, `B=4` concurrency, duplex & barge-in) or CLI:**
  ```bash
  ./start.sh smoke
  ./start.sh cli
  ./start.sh cli --image photo.png "Read the street signs in this photo."
  ./start.sh cli --duplex-video clip.mp4 --save-wav reply.wav
  ./start.sh stop
  ```

### Built-in Demo Client (`web/index.html`)

The gateway serves the standalone **SparkOmni Live Studio** client at `/` with zero build tools:
- **Live Duplex:** Stream webcam + 16 kHz microphone (or drop a local MP4/WAV), watch live
  `P(speak)` turn-taking, hear streaming 24 kHz Token2Wav audio, swap voices with zero-shot
  reference cloning, and trigger `<1 ms` **Barge-In**.
- **Omni Chat · 256K Workbench:** Attach HD images, WAV speech, or long documents, toggle
  **DSpark-15** and **Think**, watch the live 262K KV context & concurrency meter, and run
  one-click live **16K / 64K / 131K / 245K NIAH** benchmarks.
- **Standalone Demo Stages (`/demo/*`):** Live dashboards for
  [Omnimodal Blitz](demo/omni_blitz.html), [Live Film Vision](demo/live_cinema.html),
  and [262K Context Warp](demo/warp_256k.html).

### Call the API directly

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "sparkomni",
    "dspark": true,
    "messages": [{"role": "user", "content": "Explain why native 256K full-duplex inference matters on a single desktop GPU."}]
  }'
```

## API Surface

| Endpoint | Description |
|---|---|
| `GET /health` | Lock-free engine readiness, `attention_mode`, KV/scratch footprint, live concurrency & batch telemetry, Token2Wav status |
| `GET /v1/models` | OpenAI-compatible model listing (`sparkomni`, `minicpm-o-5.5`) |
| `POST /v1/chat/completions` | Concurrent continuous-batched OpenAI chat + SSE (`image_url`, `input_audio`, `enable_thinking`, `dspark`, optional `kv_bank`) |
| `POST /v1/duplex/prepare` | Initialize full-duplex TDM session (pins Bank 0 so concurrent chats route cleanly to Banks `1..N-1`) |
| `POST /v1/duplex/step` | Simultaneous 1.0 s video frame + 16 kHz audio tick -> `p_speak`, text, 25 Hz codes, 24 kHz WAV (supports `session_id`) |
| `POST /v1/duplex/barge_in` | Lock-free `<1 ms` interrupt (clears TTS/vocoder state and yields the floor) |
| `POST /v1/duplex/voice` | Live zero-shot Token2Wav voice cloning from a reference WAV (per `session_id`) |
| `POST /v1/audio/speak` | Direct 24 kHz WAV synthesis from text or acoustic codes |
| `POST /v1/reset` | Clear idle KV cache banks & GDN recurrent state (preserves active duplex unless `/v1/duplex/reset`) |

## Runtime Configuration & Precision Toggles

| Flag / Environment Variable | Default | Effect |
|---|---:|---|
| `--host` / `HOST` | `127.0.0.1` | Bind address (loopback by default; set `0.0.0.0` behind auth/TLS) |
| `--api-key` / `SPARKOMNI_API_KEY` | *(off)* | Bearer token enforced on `/v1/*` and forwarded by the Studio gateway |
| `--max-concurrent` / `MAX_CONCURRENT` | `8` | Concurrent KV slots & continuous batch size (`1..16`) |
| `--max-ctx` / `MAX_CTX` | `262144` | Primary Bank 0 context capacity (256K & full-duplex) |
| `--slot-ctx` / `SLOT_CTX` | `32768` | Secondary Banks `1..N-1` context capacity |
| `GLITTER_MINICPMO_DENSE_PREFILL` | `1` *(default)* | Exact full-context Dense FP8 KV prefill (`0` opts into experimental sparse prefill) |
| `GLITTER_MINICPMO_DENSE_DECODE` | `1` *(default)* | Exact full-context Dense FP8 KV decode (`0` opts into experimental sparse decode) |
| `GLITTER_MINICPMO_EXPERIMENTAL_SPARSE=1` | `0` *(opt-in)* | Experimental Sparse-4K bounding-box acceleration for both prefill and decode (reduces long-context accuracy) |
| `GLITTER_MINICPMO_EXPERIMENTAL_SPARSE_PREFILL=1` | `0` *(opt-in)* | Experimental Sparse-4K prefill only |
| `GLITTER_MINICPMO_EXPERIMENTAL_SPARSE_DECODE=1` | `0` *(opt-in)* | Experimental Sparse-4K decode only |
| `GLITTER_MINICPMO_BF16_ATTN=1` | `0` | Pure BF16 KV attention parity mode |

## Repository Layout

- `start.sh` — One-command launcher (`start`, `build`, `fetch`, `client`, `stop`, `status`, `smoke`, `cli`).
- `sparkle/` — Out-of-tree C++20/CUDA SM121 Sparkle plugin (`libglitter_sparkle_minicpmo.so`), native continuous-batching `sparkomni-server`, and `pack_minicpmo.py`, building against public [Enntity/glitter](https://github.com/Enntity/glitter).
- `install/` — Pinned public Glitter SDK (`glitter-source.json`), HuggingFace checkpoint manifest & SHA-256 (`checkpoints.json`, `minicpmo-5.5-nvfp4.sha256`), `build.sh`, `fetch.sh`, `Dockerfile`, `Dockerfile.token2wav`, and concurrency `smoke.py`.
- `web/index.html` — Built-in **SparkOmni Live Studio** demo client (zero build step).
- `gateway/omni_gateway.py` — Zero-dependency HTTP/SSE proxy + Bearer auth forwarding + session-aware Token2Wav streaming bridge.
- `gateway/token2wav_service.py` — Session-isolated 24 kHz streaming Token2Wav vocoder service (`23× RT`).
- `clients/sparkomni_cli.py` — Terminal REPL, vision/audio/duplex MP4 runner, and WAV synthesizer.
- `demo/` — Live demo dashboards, capture harness (`record_demos.py`), and Enntity Labs arcade derez outro (`outro.py`).
- `docs/assets/` — Arcade repo banner (`banner.png`), social preview (`social-preview.jpg`), benchmark chart, and live demo GIFs.
- `results/README.md` — Verified benchmark receipts on one NVIDIA DGX Spark.

## License

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), [SECURITY.md](SECURITY.md), and [CITATION.cff](CITATION.cff).
