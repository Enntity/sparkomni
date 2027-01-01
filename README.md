<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.png" alt="SparkOmni v0.4.4: MiniCPM-o 5.5 35B full-duplex omni-to-omni AI on one NVIDIA DGX Spark with Glitter — Quest-Hybrid-FP8 262K prefill (17.0K tok/s at 8K, 14.2K at 64K, 12.2K at 131K, 9.9K at 262K — 2.04x faster than v0.4.3), +0.0121 / +0.0092 BF16 NLL drift with 32/32 reference answers, 15/15 Protocol 6 decode gates at 228 tok/s code, 251 tok/s prose, 339 tok/s structured decode via lossless DSpark-15, 316 tok/s B=8 concurrency, and 23x RT 24 kHz voice." width="100%"></p>

# SparkOmni

**Run full-duplex vision, speech, 24 kHz voice, and continuous-batched 256K inference locally on one NVIDIA DGX Spark.**
Send live video frames, microphone audio, HD images, or 256K-token prompts to one native
C++20/CUDA SM121 server (`sparkomni-server`) powered by [Glitter](https://github.com/Enntity/glitter)
and **MiniCPM-o 5.5** (`35B-A3B` MoE, NVFP4 + MXFP8 prefill, Apache-2.0), and connect
immediately with the built-in **Live Studio** web demo client or CLI.

- **BF16-verified fidelity via native SM121 MXFP8 dense+shared prefill (`+0.0121 / +0.0092` NLL drift, `32/32` reference answers).**
  All 40 layers keep their dense recurrent/attention and shared-expert prefill projections
  in native SM121 `cuBLASLt` MXFP8 (`E4M3FN`, block-32 `UE8M0` scales) alongside NVFP4
  decode weights and `inv_g=32` W4A4 routed experts, with the stock rowwise FP8 LM head
  and FP8 router unchanged. Prompt NLL measured on the identical default prefill path (with
  no dense override on `prompt_logprobs`) clears the `+0.015` SparkModelBench BF16 tolerance
  on both slices: **`1.6868`** short (**`+0.0121`** vs official 3-start BF16 `1.6747`) and
  **`0.8277`** at 32K (**`+0.0092`** vs `0.8185`, lower NLL than `v0.4.3`'s `0.8285`), with
  **`32/32`** exact BF16 answers across serial and 4-client overlap.
- **Quest-Hybrid-FP8 262,144 (`256K`) prefill (`2.04×` faster at 262K, exact Dense FP8 decode).**
  Prompts up to `16K` run 100% exact Dense FP8 FlashAttention-2 on all 10 full-attention
  layers. Past `16K`, retrieval layers `L4` and `L5` (transformer layers 19 and 23, mask
  `0x030`) stay exact Dense FP8 while the other 8 full-attention layers run per-8-token
  Quest NVFP4 bounding-box selection (`K_mid + 0.5*K_rad`, 1,024 blocks = 8,192 exact tokens,
  `q_pool=1`, zero random MC sampling) + fused MXFP8 W16 FlashAttention-2, followed by an
  exact 512-token Dense FP8 tail. Cold prefill holds **`16,964 tok/s`** at `8K`, **`15,438 tok/s`**
  at `32K`, **`14,221 tok/s`** at `64K` (`+27%`), **`12,197 tok/s`** at `131K` (`+56%`), and
  **`9,871 tok/s`** at `262K` (`26.6 s` vs `54.2 s` in `v0.4.3`); warm exact prompt replay
  completes in `12–60 ms` via inline mid-chunk `near_end` GDN checkpoints. Decode and
  DSpark-15 verification remain 100% exact Dense FP8 (`15.39 GiB` KV across 8 banks, `+0.34 GiB`
  vs `v0.4.3`). On Protocol 6 two-hop needles (`effort=low`), `v0.4.4` scores **`18/24` (`75.0%`)**
  (`6/6` at `16K`, `6/6` at `32K`, `4/6` at `64K`, `2/6` at `128K`); set
  `GLITTER_MINICPMO_FORCE_DENSE=1` to restore all-layer Dense FP8 (`20/24` needles, `54.2 s`
  at `262K`).
- **Lossless DSpark-15 speculative decode (`228–339 tok/s`, `15/15` Protocol 6 decode gates).**
  Aligned 15-draft + anchor CUDA-graphed greedy verification delivers **`228.4 tok/s` code**,
  **`250.9 tok/s` prose**, and **`339.1 tok/s` structured JSON** on one GB10 (`n=1` Protocol 6
  session at `effort=low`, **`15/15`** gates passed and **`8/12`** RigMark Quality tasks passed),
  with exact greedy equivalence to serial `K=1` decode. `reasoning_effort=low` caps thinking
  at `4,096` tokens (`3/4` of `max_tokens` when `max_tokens >= 1024`) with a post-forced-`</think>`
  non-empty visible-token guard.
- **True continuous-batched concurrency (`316 tok/s` at `B=8`, `388 tok/s` at `B=16`).**
  Coalesced multi-slot `M=B` NVFP4/MoE/GDN decode across up to **8 default (`491K` KV tokens
  in `~40.9 GiB`)** or **16 configurable (`753K` KV tokens in `~50.1 GiB`)** concurrent KV
  banks, with automatic prefix-cache bank routing, `cache_salt` isolation,
  Shortest-Remaining-Prefill-First chunk interleaving, Bank-0 full-duplex pin protection,
  bounded queues (`429`/`503`), and session-isolated 24 kHz Token2Wav.
- **Full OpenAI & Protocol 6 benchmark API compatibility (`6/6` automated capability probes).**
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

Zero TensorRT, zero CUTLASS, and zero Python in the inference hot path. Every `v0.4.4` number
below was measured live on one idle NVIDIA DGX Spark (`GB10`, 48 SMs, 128 GB UMA) using
standalone `sparkomni-server v0.4.4` (`eb0fdaf1`, pinned Glitter `20130f11`, HF pack `b3c87b75`,
`n=1` Protocol 6 session at `effort=low`, zero custom env vars) — see [results/README.md](results/README.md) for full receipts.

### 1. Real-World Decode (`decode5`, `effort=low`, Default Quest-Hybrid-FP8 + DSpark-15)

| Lane (5 runs each, `1,010–4,529` output tokens) | `v0.4.0` | `v0.4.3` | **`v0.4.4`** | Output Gates |
|---|---:|---:|---:|---:|
| **Code** (Go package + table-driven tests) | `131.0 tok/s` | `234.1 tok/s` | **`228.4 tok/s`** | **5 / 5** |
| **Prose** (~700-word engineering memo) | `121.3 tok/s` | `260.9 tok/s` | **`250.9 tok/s`** | **5 / 5** |
| **Structured JSON** (50 exact integer-pair objects) | `53.3 tok/s` | `340.1 tok/s` | **`339.1 tok/s`** | **5 / 5** |

### 2. 262,144 (`256K`) Context Scaling — Default Quest-Hybrid-FP8 + MXFP8 Prefill

Measured cold via `/v1/completions` with exact integer token-ID arrays (`cache_salt`, `ignore_eos=true`,
median of 3 cold/warm pairs at every depth across `8K–262K` on the same server):

| Context Length | `v0.4.3` Dense FP8 | **`v0.4.4` Quest-Hybrid-FP8** | Cold TTFT (`v0.4.4`) | Warm Exact Replay | Dense FP8 `K=1` Decode |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 16,981 tok/s | **16,964 tok/s** | `0.483 s` | `12.0 ms` *(8,191 cached)* | 118.6 tok/s |
| 32,768 | 14,475 tok/s | **15,438 tok/s** *(+6.6%)* | `2.123 s` | `14.9 ms` *(32,767 cached)* | 103.2 tok/s |
| 65,536 | 11,206 tok/s | **14,221 tok/s** *(+26.9%)* | `4.608 s` | `19.4 ms` *(65,535 cached)* | 90.3 tok/s |
| 131,072 | 7,822 tok/s | **12,197 tok/s** *(+55.9%)* | `10.746 s` | `30.1 ms` *(131,071 cached)* | 70.6 tok/s |
| **262,080 (`256K`)** | 4,839 tok/s (`54.2 s`) | **9,871 tok/s** *(2.04×)* | **`26.550 s`** | **`60.2 ms`** *(262,079 cached)* | 50.3–51.7 tok/s |

### 3. Long-Context Quality, BF16 Fidelity & Compliance (`v0.4.4`, Default Quest-Hybrid-FP8)

| Check | Result | Notes |
|---|---:|---|
| Prompt NLL vs BF16 (`short` 46 chunks + `long_32k`) | **`+0.0121 / +0.0092`** | `55,671` tokens, `0` non-finite (`16.00 s`); `short` `1.6868` (PPL `5.40` vs 3-start BF16 `1.6747`), `32K` `0.8277` (PPL `2.29` vs `0.8185`), measured on identical default prefill path — both inside `+0.015` limit |
| Protocol 6 BF16 Reference Answers (`answers-v3`) | **`32 / 32`** | `16/16` serial + `16/16` 4-client overlap (`8/8 + 8/8` visible pairs) matched against official 3-start BF16 reference |
| Two-Hop Needles (`16K / 32K / 64K / 128K`, `effort=low`) | **`18 / 24` (`75.0%`)** | **`6/6` @ 16K · `6/6` @ 32K · `4/6` @ 64K · `2/6` @ 128K** (`143.5 s`); `GLITTER_MINICPMO_FORCE_DENSE=1` restores `20/24` |
| RigMark Quality (`12` agentic tasks) | **`8 / 12` PASS** | `12/12` finished cleanly in `183.5 s` (same 8 passing tasks as `v0.4.3`) |
| Protocol 6 Capability Probes (`MiniCPM-o-5.5`, `262K`) | **`6 / 6` PASS** | `text`, `chat`, `tools`, `reasoning`, `context` (`262,143` tok), `vision` PASS (`audio`/`video` verified via `smoke.py` & duplex) |
| Staggered C4 (`4 × ~18K`, 400 tokens) | **`13.40 s` median** | `3/3` rounds complete, max visible gap `0.33 s` |

### 4. Continuous-Batched Concurrency (`sparkomni-server`, End-to-End HTTP)

Single requests (`B=1`) automatically use CUDA-graphed **DSpark-15** speculative decoding
(**`228–339 tok/s`** across code, prose, and structured JSON). When `B >= 2` requests overlap,
the scheduler runs coalesced `M=B` NVFP4/MoE/GDN batched decode across independent KV banks:

| Concurrent Requests (`B`) | Aggregate Throughput | Per-User Speed | Resident Memory (`128 GB` UMA) |
|---:|---:|---:|---:|
| **1** *(DSpark-15)* | **228–339 tok/s** | 228–339 tok/s | `~40.9 GiB` *(8 banks: `262K + 7×32K`)* |
| **1** *(RigMark C1 / serial `K=1`)* | **188.6 / 115.7–125.6 tok/s** | 199.1 / 115.7–125.6 tok/s | `~40.9 GiB` *(8 banks: `491K` total KV)* |
| **2** *(Protocol 6 C2)* | **170.4 tok/s** | 89.9 tok/s | `~40.9 GiB` |
| **4** *(Protocol 6 C4)* | **238.9 tok/s** | 62.8 tok/s | `~40.9 GiB` |
| **8** *(default max, Protocol 6)* | **316.2 tok/s** | 43.1 tok/s | `~40.9 GiB` *(leaves `~87.1 GiB` free)* |
| **16** *(`--max-concurrent 16`)* | **388.0 tok/s** | 24.3 tok/s | `~50.1 GiB` *(16 banks: `753K` total KV)* |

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
- **Force 100% all-layer Exact Dense FP8 prefill (`20/24` 2-hop needles, `54.2 s` at `262K`):**
  ```bash
  GLITTER_MINICPMO_FORCE_DENSE=1 ./start.sh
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
| `GET /health` | Lock-free engine readiness, `attention_mode` (`smq2_prefill_dense_decode_fp8` for default Quest-Hybrid-FP8, `dense_fp8` with `FORCE_DENSE=1`), KV/scratch footprint, live concurrency & batch telemetry, Token2Wav status |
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
| `GLITTER_MINICPMO_PREFILL_MXFP8` | `1` *(auto)* | Native SM121 MXFP8 dense+shared prefill weights (`0` falls back to NVFP4 prefill) |
| `GLITTER_MINICPMO_INLINE_NEAR_END` | `1` | Inline mid-chunk `near_end` GDN prefix checkpointing (`0` disables inline checkpoints) |
| `GLITTER_MINICPMO_FORCE_DENSE=1` | `0` | Force 100% all-layer Exact Dense FP8 prefill and decode across all 262K tokens (disables Quest-Hybrid-FP8 `>16K` block selection) |
| `GLITTER_MINICPMO_SMQ2_DENSE_LAYERS` | `0x030` | Bitmask of full-attention layers kept Exact Dense FP8 past 16K (`0x030` = retrieval layers L4 and L5) |
| `GLITTER_MINICPMO_SMQ2_BUDGET_BLKS` | `1024` | Quest-Hybrid-FP8 per-query exact block budget (`1,024 × 8 = 8,192` exact tokens; valid `256..2048`) |
| `GLITTER_MINICPMO_SMQ2_ATTN=1` | `0` | Opt into legacy `SMQ2-8` sparse attention for both prefill and decode (faster decode at 262K; trades recall) |
| `GLITTER_MINICPMO_SMQ2_DECODE=1` | `0` | Opt into experimental `SMQ2-8` sparse decode while keeping Quest-Hybrid-FP8 prefill |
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
