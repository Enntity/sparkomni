<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.png" alt="SparkOmni: MiniCPM-o 5.5 35B full-duplex omni-to-omni AI on one NVIDIA DGX Spark with Glitter — Exact Dense FP8 262K attention by default, 227 tok/s code, 216 tok/s prose, 352 tok/s structured decode via lossless DSpark-15, 374 tok/s B=8 concurrency, and 23x RT 24 kHz voice." width="100%"></p>

# SparkOmni

**Run full-duplex vision, speech, 24 kHz voice, and continuous-batched 256K inference locally on one NVIDIA DGX Spark.**
Send live video frames, microphone audio, HD images, or 256K-token prompts to one native
C++20/CUDA SM121 server (`sparkomni-server`) powered by [Glitter](https://github.com/Enntity/glitter)
and **MiniCPM-o 5.5** (`35B-A3B` MoE, NVFP4, Apache-2.0), and connect immediately with
the built-in **Live Studio** web demo client or CLI.

- **Exact Dense FP8 FlashAttention-2 across 262,144 (`256K`) tokens by default.**
  Every full-attention layer runs exact Dense FP8 across the entire context window with zero
  sparse pruning or 2-bit KV approximation (`18,540 tok/s` prefill at `8K`, `16,691 tok/s` at
  `32K`, `12,841 tok/s` at `64K`, `8,477 tok/s` at `131K`, and `5,153 tok/s` at `262K`; exact
  prompt cache replay completes in `13–68 ms` across `8K–262K`). On two-hop needle retrieval
  (`effort=low`), Dense FP8 scores **`18/24`** overall (**`6/6`** at `16K`, **`6/6`** at
  `32K`, **`5/6`** at `64K`, **`1/6`** at `128K`), up from `2/24` in `v0.4.0`. Skipping the
  unused SMQ2 index buffers also cuts resident KV footprint by `1.26 GiB` (`15.05 GiB` across
  8 banks, `~39.2 GiB` total). Opt-in experimental `SMQ2-8` acceleration (`17.5K tok/s` at
  `262K` prefill, lower multi-hop recall past `32K`) remains available via
  `GLITTER_MINICPMO_SMQ2_ATTN=1`.
- **Lossless DSpark-15 speculative decode (`216–352 tok/s` real-world RigMark).**
  Fixing an off-by-one Markov head row shift (`r = 0..14`, full 15 drafts + anchor = 16-row
  CUDA-graphed greedy verification) lifted Protocol 5 RigMark `decode5` medians (`effort=low`,
  `15/15` gates passed) to **`227.4 tok/s` code**, **`216.3 tok/s` prose**, and
  **`351.7 tok/s` structured JSON** on one GB10 (up from `131.0 / 121.3 / 53.3 tok/s` in
  `v0.4.0`), with exact greedy equivalence to serial `K=1` decode.
- **True continuous-batched concurrency (`374 tok/s` at `B=8`, `388 tok/s` at `B=16`).**
  Coalesced multi-slot `M=B` NVFP4/MoE/GDN decode across up to **8 default (`491K` KV tokens
  in `~39.2 GiB`)** or **16 configurable (`753K` KV tokens in `~48.2 GiB`)** concurrent KV
  banks, with automatic prefix-cache bank routing, `cache_salt` isolation,
  Shortest-Remaining-Prefill-First chunk interleaving, Bank-0 full-duplex pin protection,
  bounded queues (`429`/`503`), and session-isolated 24 kHz Token2Wav.
- **Full OpenAI & benchmark API compatibility.**
  Includes `/tokenize`, `/v1/completions` (`text_completion` JSON and SSE, string or integer
  token-ID arrays, bounded `repeat_token` + `count` with pre-allocation validation), exact
  target-model `echo`/`prompt_logprobs` and chat output `logprobs` + `bytes`, `ignore_eos`,
  `reasoning_effort` (`none`..`xhigh`), `cache_salt`, `response_format` (`json_object` /
  `json_schema`), strict model alias validation (`404` on unknown model), unique completion
  and namespaced tool-call IDs, streaming `<tool_call>` tag parsing, and a configurable
  repeated-tool-call loop guard (`GLITTER_MINICPMO_TOOL_LOOP_LIMIT`).
- **Full-duplex 1 Hz TDM omni-to-omni.** Simultaneous camera + 16 kHz mic input, live
  `P(speak)` turn taking, `<1 ms` lock-free barge-in, native `Whisper-Medium 24L` audio
  (`6.76 ms`), `MiniCPMV4_7` HD vision (`43.49 ms`), CUDA-graphed `MiniCPMTTS` (`46.58 ms`),
  and streaming 24 kHz `Token2Wav` voice synthesis (`23.1×` real time).
- **One-command launch with built-in demo client.** `./start.sh` builds `sparkomni-server`
  out-of-tree against public [Enntity/glitter](https://github.com/Enntity/glitter), downloads
  and SHA-256 verifies [Enntity/MiniCPM-o-5_5-NVFP4-Sparkle](https://huggingface.co/Enntity/MiniCPM-o-5_5-NVFP4-Sparkle),
  and opens **SparkOmni Live Studio** at `http://127.0.0.1:8080`.

<p align="center">
  <img src="docs/assets/demo-duplex.gif" alt="Live 1x real-time full-duplex video and 24 kHz English voice conversation on one DGX Spark with <1 ms barge-in." width="88%">
</p>

## Results on one DGX Spark (GB10 / SM121)

Zero TensorRT, zero CUTLASS, and zero Python in the inference hot path. Every number below
was measured live on one idle NVIDIA DGX Spark (`GB10`, 48 SMs, 128 GB UMA) using standalone
`sparkomni-server v0.4.1` — see [results/README.md](results/README.md) for full receipts.

### 1. Real-World Decode (`decode5`, `effort=low`, Default Dense FP8 + DSpark-15)

| Lane (5 runs each, `1,261–2,319` output tokens) | `v0.4.0` | **`v0.4.1`** | Speedup | Output Gates |
|---|---:|---:|---:|---:|
| **Code** (Go package + table-driven tests) | `131.0 tok/s` | **`227.4 tok/s`** | `1.74×` | **5 / 5** |
| **Prose** (~700-word engineering memo) | `121.3 tok/s` | **`216.3 tok/s`** | `1.78×` | **5 / 5** |
| **Structured JSON** (50 exact integer-pair objects) | `53.3 tok/s` | **`351.7 tok/s`** | `6.60×` | **5 / 5** |

### 2. 262,144 (`256K`) Context Scaling — Default Dense FP8 vs Experimental `SMQ2-8`

Measured cold via `/v1/completions` with exact integer token-ID arrays (`cache_salt`, `ignore_eos=true`) plus warm exact-prompt replay on the same bank:

| Context Length | Default Dense FP8 Prefill | Warm Exact Replay | Dense FP8 `K=1` Decode | Experimental `SMQ2-8` Prefill | Experimental `SMQ2-8` `K=1` Decode |
|---:|---:|---:|---:|---:|---:|
| 8,192 | **18,540 tok/s** *(0.445 s)* | `13.0 ms` *(8,191 cached)* | 118.6 tok/s | 20,188 tok/s *(0.406 s)* | 115.1 tok/s |
| 32,768 | **16,691 tok/s** *(1.969 s)* | `18.3 ms` *(32,767 cached)* | 103.2 tok/s | 19,325 tok/s *(1.696 s)* | 113.5 tok/s |
| 65,536 | **12,841 tok/s** *(5.115 s)* | `24.7 ms` *(65,535 cached)* | 90.3 tok/s | 18,780 tok/s *(3.490 s)* | 110.1 tok/s |
| 131,072 | **8,477 tok/s** *(15.48 s)* | `36.4 ms` *(131,071 cached)* | 70.6 tok/s | 18,364 tok/s *(7.137 s)* | 106.3 tok/s |
| **262,080 (`256K`)** | **5,153 tok/s** *(50.91 s)* | **`68.0 ms`** *(262,079 cached)* | 50.3–51.7 tok/s | 17,484 tok/s *(14.99 s)* | 99.0–99.8 tok/s |

### 3. Long-Context Quality, Fidelity & Compliance (`v0.4.1`, Default Dense FP8)

| Check | Result | Notes |
|---|---:|---|
| Two-Hop Needles (`16K / 32K / 64K / 128K`, `effort=low`) | **`18 / 24` (`75%`)** | **`6/6` @ 16K · `6/6` @ 32K · `5/6` @ 64K** (`17/18` through 76K) · `1/6` @ 128K (up from `2/24` in `v0.4.0`) |
| Teacher-Forced Fidelity (`short` 46 chunks + `long_32k`) | **`0` non-finite** | `55,671` scored tokens · `short` PPL `5.5294`, `long_32k` PPL `2.3407`, overall PPL `3.4015` (`16.7 s`, `echo` mode) |
| API & Feature Compliance (`effort=low`, `262144` ctx) | **`10 / 11`** | `text`, `chat`, `tools`, `streaming_tools`, `reasoning`, `thinking_toggle`, `structured`, `context`, `completions`, `cached_tokens` PASS (`vision` passes 2/2 with `thinking=false`, explains color verbosely under `thinking=true`) |
| Single-Needle NIAH (`16K → 245,049` tok) | **`6 / 6` PASS** | Verified across full 256K context |

### 4. Continuous-Batched Concurrency (`sparkomni-server`, End-to-End HTTP)

Single requests (`B=1`) automatically use CUDA-graphed **DSpark-15** speculative decoding
(**`216–352 tok/s`** across prose, code, and structured JSON). When `B >= 2` requests overlap,
the scheduler runs coalesced `M=B` NVFP4/MoE/GDN batched decode across independent KV banks:

| Concurrent Requests (`B`) | Aggregate Throughput | Per-User Speed | Resident Memory (`128 GB` UMA) |
|---:|---:|---:|---:|
| **1** *(DSpark-15)* | **216–352 tok/s** | 216–352 tok/s | `~39.2 GiB` *(8 banks: `262K + 7×32K`)* |
| **1** *(serial `K=1`)* | **115.7–125.6 tok/s** | 115.7–125.6 tok/s | `~39.2 GiB` *(8 banks: `491K` total KV)* |
| **2** | **164.6 tok/s** | 82.3 tok/s | `~39.2 GiB` |
| **4** | **223.2 tok/s** | 55.8 tok/s | `~39.2 GiB` |
| **8** *(default max, `v0.4.1`)* | **374.2 tok/s** | 47.2 tok/s median | `~39.2 GiB` *(leaves `~88.8 GiB` free)* |
| **16** *(`--max-concurrent 16`)* | **388.0 tok/s** | 24.3 tok/s | `~48.2 GiB` *(16 banks: `753K` total KV)* |

- **Full-Duplex 1 Hz TDM Pipeline:** `Whisper-Medium 24L` **`6.76 ms`** / 1 s PCM ·
  `MiniCPMV4_7 27L` **`43.49 ms`** / 448×448 frame · `MiniCPMTTS 20L` **`46.58 ms`** / 1 s speech ·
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
- **Opt into experimental `SMQ2-8` long-context acceleration (`17.5K tok/s` prefill at `262K`, lower multi-hop recall past `32K`):**
  ```bash
  GLITTER_MINICPMO_SMQ2_ATTN=1 ./start.sh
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
| `GET /health` | Lock-free engine readiness, `attention_mode` (`dense_fp8` by default), KV/scratch footprint, live concurrency & batch telemetry, Token2Wav status |
| `GET /v1/models` | OpenAI-compatible model listing (`sparkomni`, `minicpm-o-5.5`); unknown model names return `404` |
| `POST /tokenize` | Tokenizer endpoint (`/tokenize` and `/v1/tokenize`) returning `tokens`, `count`, and `max_model_len` |
| `POST /v1/chat/completions` | Continuous-batched OpenAI chat + SSE (`image_url`, `input_audio`, `tools` + streaming `<tool_call>` parsing, `reasoning_effort`, `enable_thinking`, `response_format`, `logprobs`/`top_logprobs` with `bytes`, `ignore_eos`, `cache_salt`, `dspark`, optional `kv_bank`) |
| `POST /v1/completions` | Raw text completions (`text_completion` JSON and SSE, `choices[].text`, string or integer token-ID arrays, bounded `repeat_token`+`count`, `echo`+`logprobs`, `prompt_logprobs`, `ignore_eos`, `cache_salt`) |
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
| `GLITTER_MINICPMO_SMQ2_ATTN=1` | `0` | Opt into experimental `SMQ2-8` attention for both prefill and decode (`17.5K tok/s` @ 262K; trades multi-hop recall past 32K) |
| `GLITTER_MINICPMO_SMQ2_PREFILL=1` | `0` | Opt into experimental `SMQ2-8` prefill while keeping exact Dense FP8 decode |
| `GLITTER_MINICPMO_SMQ2_DECODE=1` | `0` | Opt into experimental `SMQ2-8` decode while keeping exact Dense FP8 prefill |
| `GLITTER_MINICPMO_TOOL_LOOP_LIMIT` | `3` | Suppress tool calls after N consecutive identical assistant tool invocations (`0` disables the guard) |
| `GLITTER_MINICPMO_DSPARK_LM_NVFP4=1` | `0` | Use NVFP4 Hot-49K drafter LM head (`66.7 MiB`; lossless target verify) |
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
- `results/README.md` — Verified benchmark & paired long-context quality receipts on one NVIDIA DGX Spark.

## License

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), [SECURITY.md](SECURITY.md), and [CITATION.cff](CITATION.cff).
