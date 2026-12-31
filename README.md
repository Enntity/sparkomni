<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.png" alt="SparkOmni: MiniCPM-o 5.5 35B full-duplex omni-to-omni AI on one NVIDIA DGX Spark with Glitter — SMQ2-8 lossless-recall 262K attention by default, 20.3K peak / 17.5K @ 262K tok/s prefill, 126 peak / 100 @ 262K tok/s K=1 decode, up to 202 tok/s DSpark-15, 388 tok/s batched concurrency, and 23x RT 24 kHz voice." width="100%"></p>

# SparkOmni

**Run full-duplex vision, speech, 24 kHz voice, and continuous-batched 256K inference locally on one NVIDIA DGX Spark.**
Send live video frames, microphone audio, HD images, or 256K-token prompts to one native
C++20/CUDA SM121 server (`sparkomni-server`) powered by [Glitter](https://github.com/Enntity/glitter)
and **MiniCPM-o 5.5** (`35B-A3B` MoE, NVFP4, Apache-2.0), and connect immediately with
the built-in **Live Studio** web demo client or CLI.

- **Stratified Multipole Q2 FlashAttention-2 (`SMQ2-8`) across 262,144 (`256K`) tokens by default.**
  Replaces the legacy lossy Sparse-4K mode with a persistent warp-coalesced 2-bit per-token
  key index (`Q2_g32`), 4-token FP8 prefill summaries (`K_mean4`), deterministic 256-bin Top-K
  peak selection, and deterministic stratified Horvitz-Thompson background sampling over 8-token
  blocks (`1,024` exact FP8 blocks = `8,192` tokens/head; exact Dense FP8 below `16K` prefill /
  `8K` decode). Paired with mega-fused DV=128 GDN prefill and SM121 W4A4 NVFP4 kernels, it
  delivers **`20,300 tok/s`** peak prefill, **`18,780 tok/s`** at `64K`, and **`17,484 tok/s`**
  sustained across all **`262K`** tokens (**`15.0 s` total, `3.44×`** Dense FP8), plus
  **`125.6 → 99.0–99.8 tok/s`** serial `K=1` decode (**`1.93×`** Dense FP8, **`3.17×`** BF16 —
  only `+2.0 ms/tok` across 262K) and up to **`202.4 tok/s`** lossless **DSpark-15** speculative
  decode, with **zero accuracy regression** against exact Dense FP8 (`84/84` bit-identical
  direct decode replay, `29/42` vs `28/42` short tasks, `36/36` summary facts, `-2.5%` lower
  continuation PPL, `6/6` 245K NIAH at `17.6–18.6K tok/s`).
  Force exact Dense FP8 across all 262K tokens anytime via `GLITTER_MINICPMO_FORCE_DENSE=1`
  (now `20,102 tok/s` peak / `5,081 tok/s` @ 262K).
- **True continuous-batched concurrency (`299–388 tok/s` aggregate).** Coalesced multi-slot
  `M=B` NVFP4/MoE/GDN decode across up to **8 default (`491K` KV tokens in `~40.5 GiB`)** or
  **16 configurable (`753K` KV tokens in `~49.5 GiB`)** concurrent KV banks, with automatic
  prefix-cache bank routing, Shortest-Remaining-Prefill-First chunk interleaving, Bank-0
  full-duplex pin protection, bounded queues (`429`/`503`), and session-isolated 24 kHz Token2Wav.
- **Full-duplex 1 Hz TDM omni-to-omni.** Simultaneous camera + 16 kHz mic input, live
  `P(speak)` turn taking, `<1 ms` lock-free barge-in, native `Whisper-Medium 24L` audio
  (`6.76 ms`), `MiniCPMV4_7` HD vision (`43.49 ms`), CUDA-graphed `MiniCPMTTS` (`46.58 ms`),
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
[results/README.md](results/README.md) for raw command receipts and paired quality breakdowns.

### 1. 262,144 (`256K`) Context Scaling — Default `SMQ2-8` vs Exact Dense FP8

| Context Length | Default `SMQ2-8` Prefill | Default `SMQ2-8` Decode (`K=1`) | Exact Dense FP8 Prefill | Exact Dense FP8 Decode (`K=1`) | BF16 Baseline Decode |
|---:|---:|---:|---:|---:|---:|
| 1,024 *(cold)* | **9,238 tok/s** *(111 ms)* | **123.3 tok/s** *(8.11 ms/tok)* | 9,674 tok/s *(106 ms)* | 125.6 tok/s *(7.96 ms/tok)* | 114.5 tok/s |
| 4,096 | **18,057 tok/s** *(227 ms)* | **120.8 tok/s** *(8.28 ms/tok)* | 18,323 tok/s *(224 ms)* | 121.4 tok/s *(8.24 ms/tok)* | 109.2 tok/s |
| 8,192 | **20,188–20,300 tok/s** *(404 ms)* | **115.1 tok/s** *(8.69 ms/tok)* | 20,058 tok/s *(408 ms)* | 118.6 tok/s *(8.43 ms/tok)* | 103.4 tok/s |
| 16,384 | **19,996–20,112 tok/s** *(815 ms)* | **113.6 tok/s** *(8.80 ms/tok)* | 20,102 tok/s *(815 ms)* | 113.7 tok/s *(8.79 ms/tok)* | 95.8 tok/s |
| 32,768 | **19,325 tok/s** *(1.70 s)* | **113.5 tok/s** *(8.81 ms/tok)* | 16,893 tok/s *(1.94 s)* | 103.2 tok/s *(9.69 ms/tok)* | 84.8 tok/s |
| 65,536 | **18,780 tok/s** *(3.49 s)* | **110.1 tok/s** *(9.08 ms/tok)* | 12,835 tok/s *(5.11 s)* | 90.3 tok/s *(11.08 ms/tok)* | 67.2 tok/s |
| 131,072 | **18,364 tok/s** *(7.14 s)* | **106.3 tok/s** *(9.41 ms/tok)* | 8,520 tok/s *(15.4 s)* | 70.6 tok/s *(14.17 ms/tok)* | 48.0 tok/s |
| **262,080 (`256K`)** | **17,484 tok/s** *(15.0 s, **3.44×**)* | **99.0–99.8 tok/s** (**3.17× BF16**) | 5,081 tok/s *(51.6 s)* | 50.3–51.7 tok/s | 31.5 tok/s |

### 2. Paired Long-Context Quality & Determinism (`8K–256K`)

Measured head-to-head against exact Dense FP8 across all six context lengths (`8K, 16K, 32K,
64K, 128K, 256K`) on multi-key retrieval, three-hop reasoning, cross-file formulas, summary
facts, direct decode replay, and fixed-continuation KL/perplexity (`code` + `prose` + `answer`):

| Benchmark (`8K–256K`) | Exact Dense FP8 (`DD`) | Default `SMQ2-8` (`DS` / `SS`) | Retired Sparse-4K (`v0.2.0`) |
|---|---:|---:|---:|
| Dense Repeatability (`DD2` vs `DD`) | `KL 0.000000` · `100.00%` Top-1 | Deterministic (`0` WAR races) | Non-deterministic |
| Direct Decode Replay (`8K–64K`, 84 items) | `57 / 84` | **`57 / 84`** (`84/84` bit-identical) | `14 / 84` (`0/21` @ 64K) |
| Short Retrieval & Reasoning (`42` items) | `28 / 42` | **`28 / 42`** (`DS`) · **`29 / 42`** (`SS`) | `8 / 42` |
| Summary Fact Recall (`36` items) | `36 / 36` | **`36 / 36`** (`DS` & `SS`) | `14 / 36` |
| Fixed-Continuation KL (`code+prose`) | `0.0000 nats` | **`0.0186`** (`DS`) · **`0.0427`** (`SS`) | `0.381 nats` |
| Fixed-Continuation PPL Ratio (`code+prose`) | `1.0000×` | **`0.9861×`** (`DS`) · **`0.9753×`** (`SS`) | `1.515×` (`+51.5%`) |
| Top-1 Token Agreement (`code+prose`) | `100.00%` | **`96.93%`** (`DS`) · **`94.39%`** (`SS`) | `78.5%` |
| Single-Needle NIAH (`16K → 245,049` tok) | `6 / 6 PASS` | **`6 / 6 PASS`** (`17.6K–18.6K tok/s`) | `6 / 6 PASS` |

### 3. Continuous-Batched Concurrency (`sparkomni-server`, End-to-End HTTP)

Single requests (`B=1`) automatically use CUDA-graphed **DSpark-15** speculative decoding
(**`142–179 tok/s`** default exact FP8 Hot-49K; up to **`202.4 tok/s`** Prose with opt-in NVFP4
Hot-49K drafter head). When `B >= 2` requests overlap, the native scheduler switches into true
coalesced `M=B` NVFP4/MoE/GDN batched decode across independent KV banks (`932/948` char
prefix parity vs `B=1`):

| Concurrent Requests (`B`) | Aggregate Throughput | Per-User Speed | Scaling vs `B=1` | Resident Memory (`128 GB` UMA) |
|---:|---:|---:|---:|---:|
| **1** *(DSpark-15)* | **142–202 tok/s** | 142–202 tok/s | — | `~40.5 GiB` *(8 banks: `262K + 7×32K`)* |
| **1** *(serial)* | **115.7 tok/s** | 115.7 tok/s | `1.00×` | `~40.5 GiB` *(8 banks: `491K` total KV)* |
| **2** | **164.6 tok/s** | 82.3 tok/s | `1.42×` | `~40.5 GiB` |
| **4** | **223.2 tok/s** | 55.8 tok/s | `1.93×` | `~40.5 GiB` |
| **8** *(default max)* | **299.2 tok/s** | 37.4 tok/s | **`2.59×`** | `~40.5 GiB` *(leaves `~87.5 GiB` free)* |
| **16** *(`--max-concurrent 16`)* | **388.0 tok/s** | 24.3 tok/s | **`3.35×`** | `~49.5 GiB` *(16 banks: `753K` total KV)* |

- **DSpark-15 Speculative Decode (`Hot-49K` FP8 + Confidence-Early-Exit L2 FP8 Markov + Dual-SAM Copy):**
  **156–179 tok/s** Prose (up to **202.4 tok/s** with `GLITTER_MINICPMO_DSPARK_LM_NVFP4=1`),
  **160–166 tok/s** Fibonacci/Python, **142–145 tok/s** C++20, **146–149 tok/s** JSON.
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
- **Force exact Dense FP8 across all 262,144 tokens (disables `SMQ2-8` long-context acceleration):**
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
| `GET /health` | Lock-free engine readiness, `attention_mode` (`smq2_fp8` by default), KV/scratch footprint, live concurrency & batch telemetry, Token2Wav status |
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
| `GLITTER_MINICPMO_FORCE_DENSE=1` | `0` | Force exact full-context Dense FP8 attention for both prefill and decode |
| `GLITTER_MINICPMO_DENSE_PREFILL=1` | `0` | Force exact Dense FP8 prefill while keeping `SMQ2-8` decode |
| `GLITTER_MINICPMO_DENSE_DECODE=1` | `0` | Force exact Dense FP8 decode while keeping `SMQ2-8` prefill |
| `GLITTER_MINICPMO_SMQ2_BUDGET_BLKS` | `1024` | `SMQ2-8` total 8-token block budget (`1,024` blocks = `8,192` exact FP8 tokens/head) |
| `GLITTER_MINICPMO_SMQ2_MC_BLKS` | `128` | `SMQ2-8` deterministic stratified Horvitz-Thompson background block count |
| `GLITTER_MINICPMO_DSPARK_LM_NVFP4=1` | `0` | Use NVFP4 Hot-49K drafter LM head (`66.7 MiB`, up to `202 tok/s` Prose; 100% lossless target verify) |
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
